# Reproduce the results

After the quickstart, fetch the data over HTTPS, check the GPU, then build and measure. `nvpmodel` and `tegrastats` must be on `PATH`; `nvpmodel` lives in the system sbin directory, which a user's `PATH` may leave out. A log records `UNREADABLE` for anything it cannot read, so a `power_mode` of `UNREADABLE` usually means `nvpmodel` was not found; it is also recorded when `nvpmodel -q` fails, times out or prints nothing. Run the measurements from a clean tree, one at a time, with nothing else using the GPU.

The judged runs were measured on a quieted board, and a re-measure is comparable with them only under the same conditions. These are prerequisites, not steps the commands take:

- Power mode `MAXN_SUPER` (`sudo nvpmodel -m 2`), with `nvpmodel` on `PATH` so every log records it.
- The GPU's devfreq governor reads `performance`, as every judged benchmark log records: each benchmark reads it from `/sys/class/devfreq/17000000.gpu/governor` (`GPU_GOVERNOR_FILE` in `src/peddet_orin/benchmark.py`), so `cat /sys/class/devfreq/17000000.gpu/governor` shows it; the CPU governors are left at `schedutil`. `jetson_clocks` is not run. By the author's record, the GPU governor was not changed before or after the runs; `scripts/host/host_setup.py` does not set it.
- Swap off and `vm.swappiness` set to 1; the docker, containerd, snapd, fwupd and jtop services, the docker and snapd sockets and the fwupd-refresh timer stopped; the host's other scheduled units stopped, except those the QUIET gate allows by name; and no other GPU process running.
- Before each benchmark, after a 120 s settle: a one-minute load average below 1.0, no swap in use and none swapped out, and at least 6.0 x 10^9 bytes of available memory.

The judged runs were made that way. By the author's record in Provenance, a root setup block applied the third item: it turned swap off and stopped the host services and scheduled units. By the author's record, neither the power mode nor the GPU governor was changed before or after the runs, and the logs read `MAXN_SUPER` and `performance`. That no other GPU process ran is the author's record, since every log records the other-GPU-process count as `UNREADABLE`. A run script outside this repository ran the commands below once per run, checked the last item before each benchmark as a QUIET gate, and recorded each gate's terms in `runs-repeat/<run>/quiet.txt`. This repository does not include or run those host scripts. `scripts/host/quiet.py` (the QUIET gate and the sampler) and `scripts/host/host_setup.py` (the root setup) are generic equivalents written after the judged runs, not the scripts that ran them, and no judged run used them. Before it turns swap off, `host_setup.py stop` refuses, changing nothing, unless available memory exceeds the swap in use by 1 GiB (`--margin-kb`); it bounds `swapoff` at 900 s (`--swapoff-timeout-s`) and reads back that no swap area is left, and its `SETUP` line says which of these happened. `compare_logs.py` does not check the quieting, so a re-measure made without it is not comparable with the judged runs. The earlier run in `runs/` was made without the quieting; its deviation from the judged median, shown in the repeat block, is up to 28% on the FP16 end-to-end p50; it ran on another day and commit at a one-minute load of 3.9-5.5, so the deviation is an uncontrolled before-and-after difference that also takes in code and library changes: between them the full-frame image check left the timed loop (`1c21082`) and the board's Pillow went from 12.3.0 to 13.0.0, as `constraints/jetson-orin.txt` pinned at each commit. It does not measure what the quieting is worth.

```sh
python scripts/fetch_coco.py annotations
python scripts/fetch_coco.py val
python scripts/fetch_coco.py calibration

python -m peddet_orin.gpu_check
python -m peddet_orin.export
python -m peddet_orin.engine_build --precision fp16
python -m peddet_orin.engine_build --precision int8
python -m peddet_orin.engine_build --precision fp32-trt

python -m peddet_orin.evaluate --precision fp32
python -m peddet_orin.evaluate --precision fp16
python -m peddet_orin.evaluate --precision int8
python -m peddet_orin.evaluate --precision fp32-trt

python -m peddet_orin.benchmark --precision fp32
python -m peddet_orin.benchmark --precision fp16
python -m peddet_orin.benchmark --precision int8
python -m peddet_orin.benchmark --precision fp32-trt

python -m peddet_orin.benchmark --precision fp32 --postprocess deploy
python -m peddet_orin.benchmark --precision fp16 --postprocess deploy
python -m peddet_orin.benchmark --precision int8 --postprocess deploy
python -m peddet_orin.benchmark --precision fp32-trt --postprocess deploy

python scripts/compare_logs.py runs
```

By the author's record, the three `fetch_coco.py` lines were run as written on 2026-11-19 in a fresh clone on the measured board, at a commit whose `scripts/fetch_coco.py` is the released one, and each completed. The commands are in the order the judged runs' logs record, TensorRT FP32 after INT8 at each step and the deployment-style benchmark last. `compare_logs.py` judges the TensorRT FP32 evaluation and benchmark logs and reports the deployment-style ones without judging them. On a board that is not quieted, the power and end-to-end lines may read OUT.

Each command writes a JSON log to `runs/`. A re-measure in this checkout therefore changes what the suite reads: with a new log in `runs/`, `tests/test_readme_table.py` fails, since the README's blocks are built from the committed logs. Run a re-measure in a separate clone, or move its logs out of `runs/` before running the tests. The results table is built from the judged runs committed under `runs-repeat/`, and `python scripts/generate_table.py --write` rebuilds it from them, refusing a benchmark log that times fewer than 3 repeats (`PRD.md` R-12); a re-measure does not run it, since it would show the re-measure's logs in `runs/` as the earlier run. `--data-dir`, `--engine`, `--onnx`, `--output` and `--calibration-dir` override the default locations, and `python -m peddet_orin.<command> --help` lists each command's options. A missing input stops a command with one line naming the command that makes it.

The last command checks the re-measure against the published numbers. `python scripts/compare_logs.py <runs dir>` leaves out the logs committed under `runs/`, `runs-repeat/`, `runs-superseded/`, `runs-attempts/` and `runs-unquieted/`, so the committed logs never stand in for a missing or failed one. It compares the newest eval and benchmark log of each precision with what the results table is built from, the median of the judged runs, applies the tolerances of `PRD.md` R-11 and prints one line per metric. TensorRT FP32 is judged, since the judged runs carry its logs. The deployment-style benchmark is never judged: it prints one REPORTED line per metric when the new logs carry it. It fails a precision with no new log, a dirty newest log, a log run with another runtime or other iteration counts, an INT8 build on another calibration path than the reference's, an eval or benchmark log whose engine sha256 differs from its precision's newest build's or that names no engine, a newest benchmark log whose torch, TensorRT or CUDA version differs from the reference's, and new logs from more than one commit. It also checks engine hashes: each new TensorRT eval and benchmark log must name the engine its precision's newest build log wrote, and a log or build that names none fails. It reads which logs are committed from git, at HEAD, so it runs in a git checkout and stops with one line in an unpacked archive. R-11's tolerances are wide enough that this release's unquieted pass falls inside every latency and power one, so IN does not show that a re-measure met the stated conditions.
