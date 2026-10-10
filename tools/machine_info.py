"""
Describe the machine this runs on, and with --write record it in MEASUREMENT_MACHINE.json at the
repository root. Running it with --write on a machine, and pushing the file, is how that machine
is put forward as the measurement machine; the measurement environment in config.py is then
copied from the file, and every reportable run is refused on a machine that differs from it.

    python -m tools.machine_info              # print the description
    python -m tools.machine_info --write      # print it and write MEASUREMENT_MACHINE.json

Standard library only, on Windows, macOS and Linux; torch and nvidia-smi are read when present.
A field that cannot be read is null and its reason is listed under "errors", never guessed.
"""
from __future__ import annotations
import argparse
import datetime
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "MEASUREMENT_MACHINE.json"
# The fields a reportable run must match exactly (see config.MEASUREMENT_ENV).
LOCKED = ("gpu", "torch", "cuda", "python", "nvidia_driver")


def _run(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=60).stdout.strip()


def parse_nvidia_smi(text: str) -> list[dict]:
    """Rows of `nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader,nounits`."""
    rows = []
    for line in text.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3 and parts[0]:
            rows.append({"name": parts[0], "driver": parts[1], "memory_gb": round(float(parts[2]) / 1024, 1)})
    return rows


def parse_proc_cpuinfo(text: str) -> tuple[str | None, int | None]:
    """CPU model name and number of physical cores from /proc/cpuinfo."""
    name, cores, cur = None, set(), {}
    for line in text.splitlines() + [""]:
        if not line.strip():
            if "physical id" in cur and "core id" in cur:
                cores.add((cur["physical id"], cur["core id"]))
            cur = {}
            continue
        key, _, value = line.partition(":")
        key, value = key.strip(), value.strip()
        cur[key] = value
        if key == "model name" and name is None:
            name = value
    return name, (len(cores) or None)


def parse_meminfo(text: str) -> float | None:
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            return round(int(line.split()[1]) / 2**20, 1)                     # kB to GiB
    return None


def _cpu_and_ram(errors: list[str]) -> dict:
    out = {"cpu": None, "cpu_physical_cores": None, "cpu_logical_threads": os.cpu_count(), "ram_gb": None}
    system = platform.system()
    try:
        if system == "Windows":
            import ctypes
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            out["cpu"] = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            status = MemoryStatus()
            status.dwLength = ctypes.sizeof(MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                out["ram_gb"] = round(status.ullTotalPhys / 2**30, 1)
            cores = _run(["powershell", "-NoProfile", "-Command",
                          "(Get-CimInstance Win32_Processor | Measure-Object -Property NumberOfCores -Sum).Sum"])
            out["cpu_physical_cores"] = int(cores)
        elif system == "Darwin":
            out["cpu"] = _run(["sysctl", "-n", "machdep.cpu.brand_string"])
            out["cpu_physical_cores"] = int(_run(["sysctl", "-n", "hw.physicalcpu"]))
            out["ram_gb"] = round(int(_run(["sysctl", "-n", "hw.memsize"])) / 2**30, 1)
        else:
            out["cpu"], out["cpu_physical_cores"] = parse_proc_cpuinfo(Path("/proc/cpuinfo").read_text())
            out["ram_gb"] = parse_meminfo(Path("/proc/meminfo").read_text())
    except Exception as e:                                                      # recorded, not hidden
        errors.append(f"cpu/ram: {type(e).__name__}: {e}")
    return out


def current_env(errors: list[str] | None = None) -> dict:
    """The locked fields as this machine has them: GPU name, torch and its CUDA, Python, driver."""
    errors = [] if errors is None else errors
    env = {"gpu": None, "torch": None, "cuda": None, "python": platform.python_version(), "nvidia_driver": None}
    try:
        import torch
        env["torch"], env["cuda"] = torch.__version__, torch.version.cuda
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
    except Exception as e:
        errors.append(f"torch: {type(e).__name__}: {e}")
    try:
        gpus = parse_nvidia_smi(_run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                      "--format=csv,noheader,nounits"]))
        if gpus:
            env["nvidia_driver"] = gpus[0]["driver"]
    except Exception as e:
        errors.append(f"nvidia-smi: {type(e).__name__}: {e}")
    return env


def describe() -> dict:
    errors: list[str] = []
    env = current_env(errors)
    gpus = []
    try:
        gpus = parse_nvidia_smi(_run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                      "--format=csv,noheader,nounits"]))
    except Exception:
        pass                                                                   # already listed by current_env
    win = platform.win32_ver() if platform.system() == "Windows" else None
    return {
        "utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
        "hostname": platform.node(),
        "os": {"system": platform.system(), "release": platform.release(), "version": platform.version(),
               "windows_edition": platform.win32_edition() if win else None},
        "architecture": platform.machine(),
        **_cpu_and_ram(errors),
        "gpus": gpus,
        "locked": env,
        "python_implementation": platform.python_implementation(),
        "errors": errors,
    }


def write(desc: dict, path: Path = OUT, replace: bool = False) -> str:
    """Write the description; refuse to replace one of another machine unless asked."""
    if path.exists() and not replace:
        old = json.loads(path.read_text())
        changed = [k for k in ("hostname",) if old.get(k) != desc.get(k)]
        changed += [k for k in LOCKED if old.get("locked", {}).get(k) != desc["locked"].get(k)]
        if changed:
            raise SystemExit(f"{path.as_posix()} describes another machine or environment (differs in "
                             f"{', '.join(changed)}); pass --replace only if this machine is to replace it")
    path.write_text(json.dumps(desc, indent=2) + "\n")
    return path.as_posix()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help=f"write {OUT.name} at the repository root")
    ap.add_argument("--replace", action="store_true", help="replace a description of another machine")
    args = ap.parse_args(argv)
    desc = describe()
    print(json.dumps(desc, indent=2))
    if desc["errors"]:
        print("could not read: " + "; ".join(desc["errors"]), file=sys.stderr)
    if args.write:
        print(f"-> {write(desc, replace=args.replace)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
