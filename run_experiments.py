"""IMDB duygu analizinde Transformer modellerinin zaman, bellek, enerji ve basari olcumu.

Kullanim:
    python run_experiments.py --check     # donanimi kontrol et
    python run_experiments.py --quick     # 4 model, kucuk veri, 256 ve 512 token (deneme)
    python run_experiments.py             # tam deney (kesilirse kaldigi yerden devam eder)
"""
import argparse
import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

# Hub'dan indirilen ek GPU cekirdekleri kapali: her kosum ayni standart PyTorch
# koduyla calissin (adil karsilastirma) ve kosum sirasinda indirme yapilmasin.
os.environ["USE_HUB_KERNELS"] = "NO"

MODELS = {
    "distilbert": "distilbert-base-uncased",
    "bert": "bert-base-uncased",
    "roberta": "roberta-base",
    "albert": "albert-base-v2",
}
SIZES = [1000, 5000, 10000, 25000]  # boyut deneyi (BASE_LEN token)
LENGTHS = [64, 128, 256, 512]       # uzunluk deneyi (BASE_SIZE ornek)
BASE_LEN = 256
BASE_SIZE = 5000
SEEDS = [0, 1, 2, 3, 4]
DATA_SEED = 42  # veri alt kumeleri tum modeller ve tekrarlar icin ayni


class Monitor:
    """Bir asama boyunca sure, tepe RAM/VRAM ve enerji olcer."""

    def __init__(self, device, interval=0.1):
        self.device = device
        self.interval = interval

    def __enter__(self):
        import psutil
        import torch
        from codecarbon import OfflineEmissionsTracker

        self.proc = psutil.Process()
        self.peak_ram = self.proc.memory_info().rss
        self.power = []  # (zaman, watt)
        self.nvml = None
        if self.device == "cuda":
            try:
                import pynvml
                pynvml.nvmlInit()
                uuid = str(torch.cuda.get_device_properties(0).uuid)
                if not uuid.startswith("GPU-"):
                    uuid = "GPU-" + uuid
                self.handle = pynvml.nvmlDeviceGetHandleByUUID(uuid)
                pynvml.nvmlDeviceGetPowerUsage(self.handle)
                self.nvml = pynvml
            except Exception as e:
                print(f"UYARI: NVML guc olcumu yok ({e})")
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
        self.tracker = OfflineEmissionsTracker(
            country_iso_code="TUR", save_to_file=False,
            measure_power_secs=1, log_level="error",
        )
        self.tracker.start()
        self.stop_flag = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)
        self.start = time.perf_counter()
        self.thread.start()
        return self

    def _read(self):
        self.peak_ram = max(self.peak_ram, self.proc.memory_info().rss)
        if self.nvml:
            watt = self.nvml.nvmlDeviceGetPowerUsage(self.handle) / 1000
            self.power.append((time.perf_counter(), watt))

    def _sample(self):
        self._read()
        while not self.stop_flag.wait(self.interval):
            self._read()

    def __exit__(self, *exc):
        import torch

        if self.device == "cuda":
            torch.cuda.synchronize()
        end = time.perf_counter()
        self.stop_flag.set()
        self.thread.join()
        self._read()
        self.tracker.stop()
        data = self.tracker.final_emissions_data
        gpu_j = None
        if len(self.power) > 1:
            gpu_j = sum((t2 - t1) * (p1 + p2) / 2
                        for (t1, p1), (t2, p2) in zip(self.power, self.power[1:]))
        self.result = {
            "time_s": end - self.start,
            "peak_ram_mb": self.peak_ram / 1024**2,
            "peak_vram_mb": (torch.cuda.max_memory_allocated() / 1024**2
                             if self.device == "cuda" else None),
            "energy_j": data.energy_consumed * 3.6e6,  # kWh -> J
            "cpu_energy_j": data.cpu_energy * 3.6e6,
            "gpu_energy_j": data.gpu_energy * 3.6e6,
            "ram_energy_j": data.ram_energy * 3.6e6,
            "gpu_energy_nvml_j": gpu_j,
        }
        return False


def stratified_subset(split, n):
    """Dengeli ve ic ice alt kume: 1k'lik kume 2.5k'liginin icindedir."""
    import numpy as np

    labels = np.array(split["label"])
    rng = np.random.default_rng(DATA_SEED)
    pos = rng.permutation(np.where(labels == 1)[0])[: n // 2]
    neg = rng.permutation(np.where(labels == 0)[0])[: n // 2]
    idx = rng.permutation(np.concatenate([pos, neg]))
    return split.select(idx.tolist())


def make_loader(split, tokenizer, max_len, batch_size, shuffle):
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    enc = tokenizer(list(split["text"]), truncation=True, padding="max_length",
                    max_length=max_len, return_tensors="pt")
    ds = TensorDataset(enc["input_ids"], enc["attention_mask"],
                       torch.tensor(list(split["label"])))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def run_one(args):
    """Tek konfigurasyon. Bellek olcumu temiz olsun diye ayri surecte calisir."""
    import torch
    from datasets import load_dataset
    from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                                 roc_auc_score)
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              get_linear_schedule_with_warmup, set_seed)

    set_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"

    data = load_dataset("stanfordnlp/imdb")
    train = stratified_subset(data["train"], args.size)
    test = stratified_subset(data["test"], args.test_size)

    name = MODELS[args.model]
    tokenizer = AutoTokenizer.from_pretrained(name)
    train_loader = make_loader(train, tokenizer, args.max_len, args.batch_size, True)
    test_loader = make_loader(test, tokenizer, args.max_len, args.batch_size, False)

    model = AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
    model.float().to(device)
    params = sum(p.numel() for p in model.parameters())
    size_mb = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024**2

    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
    steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, steps // 10, steps)
    scaler = torch.amp.GradScaler(device, enabled=amp)

    def forward(ids, mask, labels=None):
        with torch.autocast(device, dtype=torch.float16, enabled=amp):
            return model(input_ids=ids.to(device), attention_mask=mask.to(device),
                         labels=None if labels is None else labels.to(device))

    # Isinma: CUDA'nin ilk acilis maliyeti olcume karismasin
    model.eval()
    with torch.no_grad():
        ids, mask, _ = next(iter(test_loader))
        for _ in range(3):
            forward(ids, mask)

    # Ilk geri yayilim da isinmada yapilir (agirliklar guncellenmez)
    model.train()
    ids, mask, labels = next(iter(test_loader))
    scaler.scale(forward(ids, mask, labels).loss).backward()
    optimizer.zero_grad(set_to_none=True)

    with Monitor(device) as train_mon:
        model.train()
        for _ in range(args.epochs):
            for ids, mask, labels in train_loader:
                optimizer.zero_grad()
                loss = forward(ids, mask, labels).loss
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()

    model.eval()
    logits = []
    with Monitor(device) as infer_mon, torch.no_grad():
        for ids, mask, _ in test_loader:
            logits.append(forward(ids, mask).logits.float().cpu())
    logits = torch.cat(logits)

    y_true = list(test["label"])
    y_pred = logits.argmax(1).tolist()
    y_prob = logits.softmax(1)[:, 1].tolist()
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="binary", zero_division=0)

    # Capraz alan testi: IMDB'de egitilen model Yelp yorumlarinda (maliyet olculmez)
    yelp_scores = {"yelp_accuracy": None, "yelp_f1": None}
    if args.max_len == BASE_LEN:
        yelp = stratified_subset(load_dataset("fancyzhx/yelp_polarity")["test"],
                                 args.test_size)
        loader = make_loader(yelp, tokenizer, args.max_len, args.batch_size, False)
        pred = []
        with torch.no_grad():
            for ids, mask, _ in loader:
                pred += forward(ids, mask).logits.argmax(1).tolist()
        truth = list(yelp["label"])
        yelp_scores = {
            "yelp_accuracy": accuracy_score(truth, pred),
            "yelp_f1": precision_recall_fscore_support(
                truth, pred, average="binary", zero_division=0)[2],
        }

    row = {
        "model": args.model, "train_size": args.size, "seed": args.seed,
        "test_size": args.test_size, "epochs": args.epochs,
        "batch_size": args.batch_size, "max_len": args.max_len,
        "parameters": params, "model_size_mb": size_mb,
        "accuracy": accuracy_score(y_true, y_pred), "precision": precision,
        "recall": recall, "f1": f1, "roc_auc": roc_auc_score(y_true, y_prob),
    }
    row.update(yelp_scores)
    row.update({f"train_{k}": v for k, v in train_mon.result.items()})
    row.update({f"infer_{k}": v for k, v in infer_mon.result.items()})

    out = Path(args.out)
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, indent=2))
    tmp.replace(out)


def prefetch():
    """Model ve verileri bastan indirir; kosumlar sonra internetsiz calisir."""
    from datasets import load_dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    print("Model ve veri setleri hazirlaniyor...", flush=True)
    load_dataset("stanfordnlp/imdb")
    load_dataset("fancyzhx/yelp_polarity")
    for name in MODELS.values():
        AutoTokenizer.from_pretrained(name)
        AutoModelForSequenceClassification.from_pretrained(name, num_labels=2)
    os.environ["HF_HUB_OFFLINE"] = "1"  # alt surecler devralir


def hardware_info():
    import psutil
    import torch
    from importlib.metadata import version

    info = {
        "os": platform.platform(),
        "python": platform.python_version(),
        "cpu": platform.processor(),
        "cpu_cores": psutil.cpu_count(logical=False),
        "ram_gb": round(psutil.virtual_memory().total / 1024**3, 1),
        "gpu": None, "vram_gb": None, "cuda": torch.version.cuda,
    }
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu"] = props.name
        info["vram_gb"] = round(props.total_memory / 1024**3, 1)
    for pkg in ["torch", "transformers", "datasets", "codecarbon", "scikit-learn"]:
        info[pkg] = version(pkg)
    return info


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--quick", action="store_true")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--test-size", type=int, default=5000)
    p.add_argument("--allow-cpu", action="store_true")
    # alt surec argumanlari
    p.add_argument("--model", help=argparse.SUPPRESS)
    p.add_argument("--size", type=int, help=argparse.SUPPRESS)
    p.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    p.add_argument("--max-len", type=int, help=argparse.SUPPRESS)
    p.add_argument("--out", help=argparse.SUPPRESS)
    args = p.parse_args()

    if args.model:
        run_one(args)
        return

    info = hardware_info()
    print(json.dumps(info, indent=2))
    if args.check:
        return
    if info["gpu"] is None and not args.allow_cpu:
        sys.exit("GPU gorulmuyor. PyTorch'un CUDA surumunu kur (BENIOKU.md).")

    seeds = SEEDS
    configs = [(n, BASE_LEN) for n in SIZES]
    configs += [(BASE_SIZE, length) for length in LENGTHS if length != BASE_LEN]
    if args.quick:
        seeds, args.epochs, args.test_size = [0], 1, 200
        configs = [(200, BASE_LEN), (200, 512)]  # 512: en cok VRAM isteyen durum

    tag = (f"{'quick' if args.quick else 'full'}_bs{args.batch_size}"
           f"_ep{args.epochs}_test{args.test_size}")
    outdir = Path(__file__).parent / "results" / tag
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "hardware.json").write_text(json.dumps(info, indent=2))

    prefetch()
    # Modeller donusumlu calisir: isinma etkisi tek bir modele yigilmaz
    jobs = [(m, n, length, s) for s in seeds for n, length in configs for m in MODELS]
    for i, (model, size, length, seed) in enumerate(jobs, 1):
        out = outdir / f"{model}_n{size}_len{length}_seed{seed}.json"
        if out.exists():
            continue
        print(f"[{i}/{len(jobs)}] {model} n={size} len={length} seed={seed}", flush=True)
        t = time.time()
        cmd = [sys.executable, os.path.abspath(__file__),
               "--model", model, "--size", str(size), "--seed", str(seed),
               "--out", str(out), "--batch-size", str(args.batch_size),
               "--max-len", str(length), "--epochs", str(args.epochs),
               "--test-size", str(args.test_size)]
        if subprocess.run(cmd).returncode != 0:
            sys.exit("Kosum hata verdi. 'CUDA out of memory' ise: --batch-size 8")
        print(f"    bitti ({(time.time() - t) / 60:.1f} dk)")
    print(f"\nTamam. Simdi: python analyze.py {outdir}")


if __name__ == "__main__":
    main()
