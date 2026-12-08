"""Bir betigi calistirir, ciktiyi hem ekrana hem log dosyasina yazar."""
import subprocess
import sys

log_path, *command = sys.argv[1:]
with open(log_path, "w", encoding="utf-8") as log:
    proc = subprocess.Popen([sys.executable, "-u", *command], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True,
                            encoding="utf-8", errors="replace")
    for line in proc.stdout:
        print(line, end="", flush=True)
        log.write(line)
        log.flush()
sys.exit(proc.wait())
