# meerkat-monitor

A small monitoring class built around psutil. It records the CPU and RAM use of the current Python process between starting and stopping the monitor, so you can see afterwards what a run cost and when.

The name: in a group of meerkats, one stands sentry while the rest get on with foraging, and calls out when something is coming. This package does the same job for your code, from a background thread.

This package was previously released as `emerald-monitor` (0.1.0 and earlier). The code is the same; only the name changed, so replace `emerald_monitor` with `meerkat_monitor` in your imports.

## Install

```
pip install meerkat-monitor
```

## Usage

The simplest way is the context manager, which starts the monitor on entry and stops it on exit, even if the code inside raises:

```python
from meerkat_monitor import resource_monitor

with resource_monitor() as monitor:
    run_my_job()

logs = monitor.get_logs()
```

You can also drive the monitor by hand:

```python
from meerkat_monitor import ResourceMonitor

monitor = ResourceMonitor(logging_interval=1)   # seconds between samples
monitor.start_logging()
run_my_job()
monitor.stop_logging()
```

A monitor runs once: create a new one for each run.

### Sections

The timeline says how much memory and CPU were used and when, but not what the code was doing at the time. Wrap the stages of a run in sections to record that:

```python
with resource_monitor() as monitor:
    with monitor.section('load'):
        data = load()
    with monitor.section('invert'):
        model = invert(data)

monitor.get_section_summary()
```

`get_section_summary()` returns one row per section with its duration in seconds, peak memory and memory change in GiB, and its share of the total time.

### Plots and logs

View a plot of the logs with `monitor.plot_logs()`:

![image](https://github.com/user-attachments/assets/5b97d775-5d2e-4e13-91a9-86f9b593e2e4)

and the logs as a pandas DataFrame with `monitor_info = monitor.get_logs()`:

![image](https://github.com/user-attachments/assets/294ca81f-4cbf-4e37-a980-f0031438eac3)

`memory_rss` is the resident memory in GiB. The `cpu_times_*` columns are cumulative CPU seconds, and `elapsed_time` is seconds since the first sample. Export the logs with any pandas writer, for example `monitor_info.to_csv('monitor_log.csv', index=False)`.

See the example notebook in `example_notebooks/` for a fuller walk-through.

## Running the tests

Install the test extra and run pytest from the repository root:

```
pip install -e .[test]
pytest
```

The tests use a short sampling interval and run headlessly (matplotlib is pinned to the Agg backend), so the whole suite takes a few seconds and never opens a plot window.

## Releasing

Releases go to PyPI from GitHub Actions through PyPI trusted publishing, so no API token is stored anywhere. To release:

1. Bump `version` in `setup.py` and merge that to `master`.
2. Create a GitHub release with a tag `v<version>` (for example `v0.2.0`).
3. The `Publish to PyPI` workflow builds the sdist and wheel, checks the tag matches the version, and uploads them.
