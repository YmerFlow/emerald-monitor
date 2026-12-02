"""Check meerkat-monitor's GPU monitoring on real hardware.

Run it on the machine to check, in an environment with meerkat-monitor installed (plus the
``[nvidia]`` or ``[amd]`` extra on those GPUs, and torch if you want the framework columns):

    python -u scripts/gpu_check.py

It prints which GPU sources were found, then loads the GPU with torch matrix multiplications
inside a monitored section and prints the GPU columns and the section summary. Send the whole
output back; nothing is written to disk.
"""

import platform
import sys
import time

from meerkat_monitor import ResourceMonitor, gpu

LOAD_SECONDS = 5        # how long to keep the GPU busy [s]
MATRIX_SIZE = 4096      # side of the square matrices multiplied in the load loop

# --- what this machine has ------------------------------------------------------------------
print(f"python {sys.version.split()[0]} on {platform.system()} {platform.machine()}")
try:
    import torch   # imported before the monitor starts, as user code would
    print(f"torch {torch.__version__}, cuda available: {torch.cuda.is_available()}, "
          f"hip: {getattr(torch.version, 'hip', None)}, mps available: "
          f"{torch.backends.mps.is_available()}")
except ImportError:
    torch = None
    print("torch not installed: no GPU load and no torch columns")

sources = gpu.open_samplers()
print("GPU sources opened:", [name for name, _ in sources])
for name, sampler in sources:
    print(f"  {name}: {sampler()}")   # one raw reading per source, before any load

# --- load the GPU inside a monitored section --------------------------------------------------
if torch is not None and torch.cuda.is_available():
    device = 'cuda'
elif torch is not None and torch.backends.mps.is_available():
    device = 'mps'
else:
    device = None

monitor = ResourceMonitor(logging_interval=0.25)
monitor.start_logging()
time.sleep(1)                                   # idle baseline before the load
if device:
    with monitor.section(f'matmul on {device}'):
        a = torch.randn(MATRIX_SIZE, MATRIX_SIZE, device=device)
        b = torch.randn(MATRIX_SIZE, MATRIX_SIZE, device=device)
        t_end = time.time() + LOAD_SECONDS
        while time.time() < t_end:
            c = a @ b                           # queued asynchronously; the section syncs
    del a, b, c
time.sleep(1)                                   # idle tail after the load
monitor.stop_logging()

# --- results ----------------------------------------------------------------------------------
logs = monitor.get_logs()
gpu_cols = [c for c in logs.columns if c.startswith(gpu.GPU_PREFIXES)]
print(f"\n{len(logs)} samples, GPU columns: {gpu_cols}")
if gpu_cols:
    print(logs[['elapsed_time'] + gpu_cols].describe().loc[['min', 'max']].T.to_string())
if monitor.marks:
    print("\nsection summary:")
    print(monitor.get_section_summary().T.to_string())
