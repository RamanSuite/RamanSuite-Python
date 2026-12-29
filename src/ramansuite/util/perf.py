"""How hard RamanSuite drives this machine, one place for all of it (Perf.m).

    s = settings()            the current settings
    save(s)                   keep and apply new ones
    info = detect()           what this machine has
    s = preset("low")         "low" | "balanced" | "high" | "auto"

Used by the code that does the work:

    if use_workers(n): pool = executor() ...
    x, y = decimate(x, y)

The settings live in a JSON file in the user's settings folder, so they
follow the user on Windows, macOS and Linux and survive reinstalling.

Differences from 1.3.0: the GPU setting is kept but there is no GPU path
(numpy/scipy run on the CPU); "threads" and "processes" pools are
concurrent.futures executors.
"""

from __future__ import annotations

import json
import math
import os
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np

MIN_PARALLEL_JOBS = 16
GPU_MIN_ELEMENTS = 2e5

_S: dict | None = None
_I: dict | None = None
_POOL = None


def settings_folder() -> Path:
    """Where RamanSuite keeps its settings for this user."""
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming"))
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    return base / "RamanSuite"


def _file() -> Path:
    return settings_folder() / "performance.json"


def defaults() -> dict:
    return dict(Preset="auto", Threads=0, Workers="off", NWorkers=0, GPU="off",
                PlotPoints=4000, DeferHidden=True)


def settings(fresh: bool = False) -> dict:
    global _S
    if _S is None or fresh:
        S = defaults()
        f = _file()
        if f.is_file():
            try:
                saved = json.loads(f.read_text(encoding="utf-8"))
                for k in S:
                    if k in saved:
                        S[k] = saved[k]
            except (OSError, ValueError):
                pass
        else:
            S = preset("auto")
        _S = S
    return dict(_S)


def save(s: dict) -> None:
    d = defaults()
    s = {**d, **{k: v for k, v in s.items() if k in d}}
    f = _file()
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(s, indent=2), encoding="utf-8")
    settings(True)
    apply()


def preset(name: str, info: dict | None = None) -> dict:
    info = info or detect()
    if name == "auto":
        s = preset(recommend(info), info)
        s["Preset"] = "auto"
        return s
    s = defaults()
    s["Preset"] = name
    if name == "low":
        s.update(Workers="off", GPU="off", PlotPoints=1500)
    elif name == "balanced":
        s.update(Workers="threads" if info["Cores"] >= 4 else "off", GPU="off", PlotPoints=4000)
    elif name == "high":
        s.update(Workers="threads", GPU="off", PlotPoints=0)
    else:
        raise ValueError(f"Preset must be auto, low, balanced or high; got {name}.")
    return s


def recommend(info: dict) -> str:
    ram = info["RAMGB"]
    if (math.isfinite(ram) and ram < 4) or info["Cores"] <= 2:
        return "low"
    if (not math.isfinite(ram) or ram >= 16) and info["Cores"] >= 8:
        return "high"
    return "balanced"


def apply() -> None:
    """Threads for the maths libraries: the number chosen under Hardware &
    speed, or (automatic) what the libraries pick themselves."""
    n = int(settings()["Threads"])
    try:
        from threadpoolctl import threadpool_limits
        threadpool_limits(n if n > 0 else None)
    except Exception:  # noqa: BLE001 (without threadpoolctl the libraries keep their own choice)
        pass


def solver_threads():
    """A context for one fit's solver. A spectrum's Jacobian is small (about
    a thousand rows by tens of columns), and the linear algebra on it runs
    two to three times faster on one thread than spread over every core, so
    with Maths threads on automatic a fit uses one; a number chosen by hand
    is used as it is. The answer is the same either way."""
    from contextlib import nullcontext
    if int(settings()["Threads"]) > 0:
        return nullcontext()
    try:
        from threadpoolctl import threadpool_limits
        return threadpool_limits(1, user_api="blas")
    except Exception:  # noqa: BLE001
        return nullcontext()


def detect(fresh: bool = False) -> dict:
    """What this machine has: OS, CPU, cores, memory."""
    global _I
    if _I is not None and not fresh:
        return dict(_I)
    logical = os.cpu_count() or 1
    cores = _physical_cores() or logical
    info = dict(Arch=platform.machine(), OS={"win32": "Windows", "darwin": "macOS"}.get(sys.platform, "Linux"),
                Python=platform.python_version(), Cores=cores, Logical=logical,
                AutoThreads=cores, CPU=_cpu_name(), RAMGB=_ram_gb(), HasPCT=True,
                GPUProbed=False, GPUReady=False, GPUName="not used", GPUMemGB=math.nan,
                GPUNote="RamanSuite computes on the CPU.")
    _I = info
    return dict(info)


def use_workers(n_jobs: int, min_jobs: int = MIN_PARALLEL_JOBS) -> bool:
    s = settings()
    return s["Workers"] != "off" and n_jobs >= min_jobs


def executor():
    """The pool the settings ask for (started once), or None."""
    global _POOL
    s = settings()
    if s["Workers"] == "off":
        return None
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
    want = ThreadPoolExecutor if s["Workers"] == "threads" else ProcessPoolExecutor
    if _POOL is not None and not isinstance(_POOL, want):
        _POOL.shutdown(wait=False)
        _POOL = None
    if _POOL is None:
        n = int(s["NWorkers"]) or detect()["AutoThreads"]
        _POOL = want(max_workers=n)
    return _POOL


def decimate(x, y, max_pts: int | None = None):
    """Fewer points for drawing, keeping each bucket's lowest and highest point."""
    if max_pts is None:
        max_pts = int(settings()["PlotPoints"])
    x = np.asarray(x)
    y = np.asarray(y)
    n = x.size
    if max_pts <= 0 or n <= max_pts:
        return x, y
    nb = max(1, max_pts // 2)
    edges = np.round(np.linspace(0, n, nb + 1)).astype(int)
    keep = np.zeros(n, bool)
    Y = y.reshape(n, -1)
    for b in range(nb):
        i0, i1 = edges[b], edges[b + 1]
        if i1 <= i0:
            continue
        seg = Y[i0:i1]
        keep[i0 + np.nanargmin(np.where(np.isnan(seg), np.inf, seg), axis=0)] = True
        keep[i0 + np.nanargmax(np.where(np.isnan(seg), -np.inf, seg), axis=0)] = True
    keep[[0, n - 1]] = True
    return x[keep], (y[keep] if y.ndim == 1 else y[keep, :])


def find_gpu() -> dict:
    """The graphics card, as the driver reports it: Name, MemGB (nan if not
    known), NVIDIA. Looked for by NVIDIA's own tool first (name and memory
    exact), then by what Windows lists. {} when there is none."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, creationflags=_NO_WINDOW)
        line = out.stdout.strip().splitlines()[0] if out.returncode == 0 and out.stdout.strip() else ""
        if line:
            name, mib = (x.strip() for x in line.rsplit(",", 1))
            return dict(Name=name, MemGB=float(mib) / 1024, NVIDIA=True)
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    if sys.platform == "win32":
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-Command",
                                  "(Get-CimInstance Win32_VideoController).Name"],
                                 capture_output=True, text=True, timeout=10, creationflags=_NO_WINDOW)
            names = [n.strip() for n in out.stdout.splitlines() if n.strip()]
            # a separate card before the one built into the processor
            names.sort(key=lambda n: not any(k in n for k in ("NVIDIA", "AMD", "Radeon", "Arc")))
            if names:
                return dict(Name=names[0], MemGB=math.nan, NVIDIA="NVIDIA" in names[0])
        except (OSError, subprocess.SubprocessError):
            pass
    return {}


# ---------------------------------------------------------------------------------
# no console window flashing up when the desktop app asks Windows something
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _win_physical_cores() -> int:
    """Physical cores from Windows itself (GetLogicalProcessorInformationEx,
    one record per core): microseconds, where asking PowerShell took 1.5 s
    at every start."""
    import ctypes
    import struct
    k = ctypes.windll.kernel32
    n = ctypes.c_ulong(0)
    k.GetLogicalProcessorInformationEx(0, None, ctypes.byref(n))      # 0: RelationProcessorCore
    if not n.value:
        return 0
    buf = ctypes.create_string_buffer(n.value)
    if not k.GetLogicalProcessorInformationEx(0, buf, ctypes.byref(n)):
        return 0
    count, off = 0, 0
    while off + 8 <= n.value:
        rel, size = struct.unpack_from("<II", buf, off)
        if size <= 0:
            break
        count += rel == 0
        off += size
    return count


def _physical_cores() -> int:
    try:
        if sys.platform == "win32":
            return _win_physical_cores()
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.physicalcpu"], capture_output=True, text=True)
            return int(out.stdout.strip())
        ids = set()
        for block in Path("/proc/cpuinfo").read_text().split("\n\n"):
            phys = core = None
            for line in block.splitlines():
                if line.startswith("physical id"):
                    phys = line.split(":")[1].strip()
                elif line.startswith("core id"):
                    core = line.split(":")[1].strip()
            if core is not None:
                ids.add((phys, core))
        return len(ids)
    except Exception:  # noqa: BLE001
        return 0


def _cpu_name() -> str:
    try:
        if sys.platform == "win32":
            import winreg
            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                               r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return " ".join(str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).split())
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                 text=True)
            return out.stdout.strip()
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return " ".join(line.split(":", 1)[1].split())
    except Exception:  # noqa: BLE001
        pass
    return platform.processor() or "unknown"


def _ram_gb() -> float:
    try:
        if sys.platform == "win32":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong),
                            ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong),
                            ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("sullAvailExtendedVirtual", ctypes.c_ulonglong)]
            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.ullTotalPhys / 2 ** 30
        if sys.platform == "darwin":
            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True)
            return int(out.stdout) / 2 ** 30
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal"):
                return int(line.split()[1]) / 2 ** 20
    except Exception:  # noqa: BLE001
        pass
    return math.nan
