# Changelog

Notable changes to meerkat-monitor, newest first. Versions follow the release tags (`v<version>`) and the PyPI releases. When releasing, change the version's "unreleased" to the release date and use its section as the GitHub release notes.

## 0.3.0 - unreleased

### Added

- GPU monitoring alongside CPU and RAM, on by default; `ResourceMonitor(gpu=False)` turns it off. Sources, each used only when present:
  - PyTorch: allocated and reserved memory per CUDA device (ROCm builds included) and on Apple MPS.
  - JAX: memory in use and peak per GPU device.
  - NVIDIA: whole-GPU memory, utilization and power, with the new `[nvidia]` extra.
  - AMD: whole-GPU VRAM, graphics activity and socket power, with the new `[amd]` extra.
  - Apple: GPU utilization and GPU memory in use, read from `ioreg`.
- GPU columns in `get_logs()` with the unit in the name, GPU memory and utilization panels in `plot_logs()`, and per-section GPU memory peaks in `get_section_summary()`.
- `section(..., sync=True)`: sections wait for queued PyTorch GPU work at their start and end, so their times include it.
- `scripts/gpu_check.py` to check GPU monitoring on a real machine.

## 0.2.0 - 2026-12-02

First release under the name meerkat-monitor; previously released as emerald-monitor. Import `meerkat_monitor` instead of `emerald_monitor`. The monitoring code is unchanged from 0.1.0.

### Changed

- Package renamed to `meerkat-monitor` (import `meerkat_monitor`).
- License metadata is an SPDX `License-Expression: MIT`.
- The memory plot axes are labeled GiB, the unit `memory_rss` is in.
- Releases are built and uploaded by GitHub Actions through PyPI trusted publishing.

### Fixed

- The source distribution now includes `tests/conftest.py`, `tests/helpers.py` and `pytest.ini`, so its tests run.
- The `section()` docstring no longer says `plot_logs()` shades sections.

## 0.1.0 - 2026-09-29

Released as emerald-monitor.

### Added

- `resource_monitor()` context manager that starts and stops a monitor around a block.
- Sections: `section()` and `mark()` label spans of a run, and `get_section_summary()` gives each section's duration, peak memory and memory change.
- A pytest suite.

### Fixed

- `get_logs()` could raise `IndexError` when called while the monitor was sampling; each sample is now stored as one record.
- `stop_logging()` now waits for the sampling thread to exit, so no sample is added after it returns.

### Changed

- numpy is no longer pinned to 1.26.4.

## 0.0.2 - 2024-09-01

Released as emerald-monitor. First release: `ResourceMonitor` samples a process's CPU times and resident memory between `start_logging()` and `stop_logging()`, with `get_logs()` returning a DataFrame and `plot_logs()` plotting memory, CPU times and their changes.
