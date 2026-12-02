"""GPU samplers for ResourceMonitor.

Two kinds of source are read:

- Framework sources (PyTorch, JAX) report the memory the process's own tensors and arrays hold.
  They work on any GPU the framework supports, but only see that framework's allocations.
- Device sources (NVIDIA, AMD, Apple) report the whole GPU: memory used, utilization and power.
  They see everything on the card, including other processes.

Every sampler returns a dict of ``column name -> value`` with the unit in the column name, so
``get_logs()`` can add the columns as they come. A source that is not present on this machine
returns nothing (framework sources) or is never opened (device sources).

The monitor never imports torch or JAX itself, and never touches a GPU the caller's code has not
already started using: doing so could create a GPU context or, for JAX, preallocate most of the
GPU's memory.
"""

import importlib
import math
import re
import subprocess
import sys

GIB = 1024 ** 3   # bytes per GiB, the memory unit used by every column here and by memory_rss

# Column prefixes that mark a GPU column in get_logs(); used to pick them out for plots/summaries.
GPU_PREFIXES = ('torch_', 'jax_', 'nvidia', 'amd', 'apple')


def sample_torch():
    """Read PyTorch's allocator memory [GiB] per GPU device, or ``{}`` if torch is not in use.

    Returns
    -------
    dict
        ``torch_cuda<i>_allocated_gib`` / ``torch_cuda<i>_reserved_gib`` for each CUDA device
        (ROCm builds of torch report through the same ``torch.cuda`` API, so AMD GPUs appear here
        as ``cuda`` too), and ``torch_mps_allocated_gib`` / ``torch_mps_driver_gib`` on Apple
        Silicon. Allocated is memory held by live tensors; reserved/driver is what the allocator
        has taken from the device, which is what other processes see as used.
    """
    # Only look if the caller's code already imported torch; importing it here would take
    # seconds and load a GPU runtime the caller may not want.
    torch = sys.modules.get('torch')
    if torch is None:
        return {}
    out = {}
    # is_initialized() stays False until the caller's code first uses CUDA, so this never
    # creates a CUDA context on the caller's behalf.
    if torch.cuda.is_initialized():
        for i in range(torch.cuda.device_count()):
            out[f'torch_cuda{i}_allocated_gib'] = torch.cuda.memory_allocated(i) / GIB
            out[f'torch_cuda{i}_reserved_gib'] = torch.cuda.memory_reserved(i) / GIB
    # Apple Silicon. MPS has no "is initialized" flag; asking for its memory is cheap and does
    # not allocate anything, so read it whenever MPS exists.
    if _mps_available(torch):
        out['torch_mps_allocated_gib'] = torch.mps.current_allocated_memory() / GIB
        out['torch_mps_driver_gib'] = torch.mps.driver_allocated_memory() / GIB
    return out


def sample_jax():
    """Read JAX device memory [GiB] per GPU device, or ``{}`` if JAX is not in use.

    Returns
    -------
    dict
        ``jax_<platform><id>_in_use_gib`` and ``jax_<platform><id>_peak_gib`` for each local
        device that reports memory statistics (GPU devices do; CPU devices do not).
    """
    jax = sys.modules.get('jax')
    if jax is None:
        return {}
    # Asking JAX for its devices initializes its backends, and on a GPU that preallocates most
    # of the device memory. Only read once the caller's own code has initialized them. This
    # flag is private to JAX; if a JAX release removes it the AttributeError surfaces and the
    # monitor drops this source with a warning rather than risk the preallocation.
    xla_bridge = importlib.import_module('jax._src.xla_bridge')
    if not xla_bridge.backends_are_initialized():
        return {}
    out = {}
    for device in jax.local_devices():
        stats = device.memory_stats()   # None for CPU devices
        if not stats:
            continue
        name = f'jax_{device.platform}{device.id}'
        out[f'{name}_in_use_gib'] = stats['bytes_in_use'] / GIB
        if 'peak_bytes_in_use' in stats:
            out[f'{name}_peak_gib'] = stats['peak_bytes_in_use'] / GIB
    return out


def open_nvidia():
    """Open NVIDIA's management library (NVML) and return a sampler, or None if unavailable.

    Needs the ``nvidia-ml-py`` package (``pip install meerkat-monitor[nvidia]``) and an NVIDIA
    driver. Devices are numbered as NVML numbers them, which inside a container is the GPUs the
    container was given.

    Returns
    -------
    callable or None
        A function returning, per device ``i``: ``nvidia<i>_mem_used_gib``,
        ``nvidia<i>_mem_total_gib`` [GiB], ``nvidia<i>_util_pct`` [%, share of the last sample
        period a kernel was running] and ``nvidia<i>_power_w`` [W]. A reading the GPU does not
        support, or that fails with NVML's "Unknown" error, is NaN for that sample. None when
        the package or the driver is missing.
    """
    try:
        import pynvml
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
    except (pynvml.NVMLError_LibraryNotFound, pynvml.NVMLError_DriverNotLoaded):
        # Package installed but no NVIDIA driver on this machine: nothing to monitor.
        return None
    handles = [pynvml.nvmlDeviceGetHandleByIndex(i) for i in range(pynvml.nvmlDeviceGetCount())]
    if not handles:
        return None

    def _or_nan(read, handle):
        """Return read(handle), or NaN if the GPU can't give that reading right now."""
        try:
            return read(handle)
        except (pynvml.NVMLError_NotSupported, pynvml.NVMLError_Unknown):
            # NotSupported: this GPU model never gives the reading.
            # Unknown: a passing failure. Seen on a Windows laptop GPU, where utilization fails
            # on every other call while the GPU is idle and works on the next one. Either way
            # this sample gets NaN and the next sample tries again; any other NVML error still
            # propagates and drops the source.
            return math.nan

    def sample():
        out = {}
        for i, handle in enumerate(handles):
            # bytes; NaN for both if this sample's reading fails
            used = _or_nan(lambda h: pynvml.nvmlDeviceGetMemoryInfo(h).used, handle)
            total = _or_nan(lambda h: pynvml.nvmlDeviceGetMemoryInfo(h).total, handle)
            out[f'nvidia{i}_mem_used_gib'] = used / GIB
            out[f'nvidia{i}_mem_total_gib'] = total / GIB
            out[f'nvidia{i}_util_pct'] = _or_nan(
                lambda h: pynvml.nvmlDeviceGetUtilizationRates(h).gpu, handle)
            # NVML reports power in milliwatts
            out[f'nvidia{i}_power_w'] = _or_nan(pynvml.nvmlDeviceGetPowerUsage, handle) / 1000
        return out
    return sample


def open_amd():
    """Open AMD's management library (AMD SMI) and return a sampler, or None if unavailable.

    Needs the ``amdsmi`` package (``pip install meerkat-monitor[amd]``, Linux x86-64 only) and a
    ROCm driver.

    Returns
    -------
    callable or None
        A function returning, per device ``i``: ``amd<i>_mem_used_gib``, ``amd<i>_mem_total_gib``
        [GiB, VRAM], ``amd<i>_util_pct`` [%, graphics engine activity] and ``amd<i>_power_w``
        [W, socket power]. Readings the GPU does not support come back as NaN. None when the
        package or the driver is missing.
    """
    try:
        import amdsmi
    except ImportError:
        return None
    try:
        amdsmi.amdsmi_init()
    except amdsmi.AmdSmiLibraryException:
        # Package installed but no ROCm driver / AMD GPU on this machine.
        return None
    handles = amdsmi.amdsmi_get_processor_handles()
    if not handles:
        return None
    vram = amdsmi.AmdSmiMemoryType.VRAM

    def sample():
        out = {}
        for i, handle in enumerate(handles):
            out[f'amd{i}_mem_used_gib'] = amdsmi.amdsmi_get_gpu_memory_usage(handle, vram) / GIB
            out[f'amd{i}_mem_total_gib'] = amdsmi.amdsmi_get_gpu_memory_total(handle, vram) / GIB
            # AMD SMI returns the string "N/A" for readings a GPU does not support
            out[f'amd{i}_util_pct'] = _number(amdsmi.amdsmi_get_gpu_activity(handle)['gfx_activity'])
            out[f'amd{i}_power_w'] = _number(amdsmi.amdsmi_get_power_info(handle)['socket_power'])
        return out
    return sample


def open_apple():
    """Return a sampler for the Apple GPU from ``ioreg``, or None if this is not a Mac with one.

    ``ioreg`` needs no special permissions. Its GPU statistics are not a documented Apple
    interface, so a macOS update could change them; if parsing then fails, the monitor drops
    this source with a warning.

    Returns
    -------
    callable or None
        A function returning, per GPU ``i``: ``apple<i>_util_pct`` [%, device utilization] and
        ``apple<i>_mem_used_gib`` [GiB, unified memory the GPU has in use]. None when not on
        macOS or when no GPU statistics are reported.
    """
    if sys.platform != 'darwin':
        return None
    if not parse_ioreg(_run_ioreg()):
        return None

    def sample():
        out = {}
        for i, (util_pct, mem_bytes) in enumerate(parse_ioreg(_run_ioreg())):
            out[f'apple{i}_util_pct'] = util_pct
            out[f'apple{i}_mem_used_gib'] = mem_bytes / GIB
        return out
    return sample


def parse_ioreg(text):
    """Pull ``(utilization %, GPU memory in use [bytes])`` per GPU out of ``ioreg`` output.

    Parameters
    ----------
    text : str
        Output of ``ioreg -r -d 1 -w 0 -c IOAccelerator``.

    Returns
    -------
    list of tuple
        One ``(util_pct, mem_bytes)`` per GPU that reports both values; empty if none do.
    """
    gpus = []
    # Each GPU has one PerformanceStatistics = {...} block on a single line (-w 0 = no wrapping)
    for block in re.findall(r'"PerformanceStatistics" = \{([^}]*)\}', text):
        util = re.search(r'"Device Utilization %"=(\d+)', block)
        mem = re.search(r'"In use system memory"=(\d+)', block)
        if util and mem:
            gpus.append((float(util.group(1)), float(mem.group(1))))
    return gpus


def synchronize():
    """Wait for PyTorch work queued on any GPU to finish, so CPU-side timestamps include it.

    Does nothing if torch is not imported or no GPU is in use. JAX has no equivalent call that
    waits for all queued work, so JAX work is not waited for.
    """
    torch = sys.modules.get('torch')
    if torch is None:
        return
    if torch.cuda.is_initialized():
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)
    # Only sync MPS if something has been put on it; there is nothing to wait for otherwise.
    if _mps_available(torch) and torch.mps.current_allocated_memory() > 0:
        torch.mps.synchronize()


def open_samplers():
    """Open every GPU source available here.

    Returns
    -------
    list of (str, callable)
        ``(source name, sampler)`` pairs. The framework samplers are always included because the
        caller may import torch or JAX after the monitor starts; they return ``{}`` until then.
        A device source that fails to open for a reason other than "not present" is reported
        and left out, so CPU/RAM monitoring still runs.
    """
    samplers = [('torch', sample_torch), ('jax', sample_jax)]
    for name, opener in (('nvidia', open_nvidia), ('amd', open_amd), ('apple', open_apple)):
        try:
            sampler = opener()
        except Exception as e:
            # Report and carry on: a broken GPU library should not stop CPU/RAM monitoring.
            print(f"meerkat-monitor: could not open {name} GPU monitoring ({e!r}); skipping it.")
            continue
        if sampler is not None:
            samplers.append((name, sampler))
    return samplers


def _mps_available(torch):
    """True if this torch build has Apple's MPS backend and the machine supports it."""
    return hasattr(torch, 'mps') and torch.backends.mps.is_available()


def _number(value):
    """Turn a reading into a float, with AMD SMI's "N/A" (and other non-numbers) as NaN."""
    return float(value) if isinstance(value, (int, float)) else math.nan


def _run_ioreg():
    """Return the text ``ioreg`` prints for the GPU (IOAccelerator) entries."""
    return subprocess.run(['ioreg', '-r', '-d', '1', '-w', '0', '-c', 'IOAccelerator'],
                          capture_output=True, text=True, check=True, timeout=5).stdout
