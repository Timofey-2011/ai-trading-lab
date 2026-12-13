import csv
import shutil
import subprocess

import psutil


def gpu_status():
    executable = shutil.which("nvidia-smi")
    if not executable:
        return None
    try:
        result = subprocess.run(
            [executable, "--query-gpu=name,utilization.gpu,memory.used,memory.total",
             "--format=csv,noheader,nounits"],
            capture_output=True, check=True, timeout=2, text=True, errors="replace",
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        name, load, used, total = next(csv.reader(result.stdout.splitlines()))
        return {"name": name.strip(), "percent": int(load), "used_mib": int(used),
                "total_mib": int(total)}
    except (OSError, subprocess.SubprocessError, ValueError, StopIteration):
        return None


def resources():
    cpu_percent = psutil.cpu_percent(interval=0.15)
    memory = psutil.virtual_memory()
    return {
        "cpu_percent": cpu_percent,
        "ram_percent": memory.percent,
        "ram_total_mib": memory.total // 1024**2,
        "gpu": gpu_status(),
    }
