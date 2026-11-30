# peddet-orin

A measurement harness and record for one detector on one board: torchvision's SSDLite320 MobileNetV3-Large with its COCO weights, on a Jetson Orin Nano Super under JetPack 7.

It is for engineers who want to know what this detector costs per frame on this board, in PyTorch and in TensorRT at FP32, FP16 and INT8. Each table cell is computed from the summary fields of a committed run log, and no percentile, power mean or AP in them can be recomputed from committed data, since the logs hold no per-iteration timings, power readings or detections (the unquieted pass's benchmark logs in `runs-unquieted/` carry raw per-iteration side files, which `scripts/recompute_stats.py` replays, but no figure from that pass is in a table); the statements made "by the author's record" rest on host records that are not in this repository.

What the code does, from a checkout on the board: the ONNX export, the TensorRT engine builds, the COCO val2017 person evaluation, and the latency, power and memory benchmarks; CI runs the CPU tests. The judged runs ran these steps end to end at `8427133`. Code whose `src/` tree is this release's ran them end to end once on the board, on 2026-11-28, unquieted and not judged (`runs-unquieted/`, in no table). That pass's records cite a commit of the unpublished release branch that the public history does not hold; by the author's record its `src/` tree is `aa91e987cba62529bf7da652f4fd2bc7ee810e8c`, the same tree id as this release's `src/` (`git rev-parse v0.1.2:src`); that the pass's commit held it cannot be checked from this repository. Its GPU tests ran on the board the same day (Results).

The procedure the judged runs were measured by is not published: the scripts that quieted the host and ran the jobs, and the root block that set the host up, are outside this repository, so the conditions of those runs cannot be reproduced from it alone. The Quickstart section below names the three scripts that ran the jobs by their sha256, and [Provenance](docs/provenance.md) gives the author's record of what the root block did.

| Use it for | Not for |
|---|---|
| A Jetson Orin Nano Super on JetPack 7 | JetPack 6, which is not supported, or another board |
| One model: SSDLite320 MobileNetV3-Large with its COCO weights, at batch size 1 | Other models, input sizes or batch sizes |
| Person AP at torchvision's evaluation score threshold of 0.001 | Accuracy at a deployment threshold: AP is measured only at 0.001 |
| A host quieted for the window, with a QUIET gate before each benchmark, not checked during it, in `MAXN_SUPER`, with the GPU clock governor at `performance` (by the author's record; not set by this repository) | A loaded host or another power mode |
| Running from a source checkout | Use as an installed library |
| JPEG images from COCO val2017 | Camera input or a ROS 2 node: neither is provided |

Three words used below. A judged run is one of the three complete runs at commit `8427133`, runs 6, 7 and 8 on 2026-11-18, whose logs give every figure in the results tables; each cell is their median. A QUIET gate is the check made before each benchmark that the board met the gate's terms: after a 120 s settle, a one-minute load average below 1.0, no swap in use and none swapped out, at least 6.0 x 10^9 bytes of available memory, and no watched host unit or process active beyond those the window allowed. R-11 is the requirement in `PRD.md` that the judged runs agree with their median within set tolerances: AP and AP50 within 0.10 points (0.50 at INT8), engine p50 within 10%, end-to-end p50 within 15% and power within 10%. R-11 judges each run against a median that is one of the three, so it reports how far they spread, and the run that is the median always passes; the leave-one-out check is planned (`QUEUE.md`). R-11's tolerances are wide enough that this release's unquieted pass falls inside every latency and power one, so IN does not show that a re-measure met the stated conditions.

<!-- summary:begin -->
Person detection with torchvision's SSDLite320 MobileNetV3-Large and its COCO weights on a Jetson Orin Nano Super, batch size 1; the median of the 3 judged runs at commit `8427133`:

| Device and precision | Engine p50 (ms) | End-to-end p50, evaluation setting (ms) | End-to-end p50, deploy-style (ms) | Person AP@[.5:.95], evaluation setting | Postprocess share of end-to-end p50, evaluation setting | From the logs |
|---|---|---|---|---|---|---|
| GPU, PyTorch FP32 (PyTorch baseline) | 30.3 | 88.2 | 41.1 | 28.01 | 54.1% | PyTorch warned at first CUDA use: "No published PyTorch CUDA builds for release 2.14.1+cu130 support this GPU." |
| GPU, TensorRT FP32 (precision baseline) | 5.8 | 60.9 | 16.4 | 28.01 | 74.8% | TensorRT builder flags none |
| GPU, TensorRT FP16 | 3.8 | 58.7 | 14.2 | 28.01 | 77.4% | TensorRT builder flags FP16, TF32 |
| GPU, TensorRT INT8 | 3.6 | 63.4 | 14.1 | 26.83 | 80.4% | TensorRT builder flags FP16, INT8, TF32 |

The millisecond and watt cells are rounded to one decimal; the ranges in the notes below are given to two, so a cell can read just outside the range of the runs it is the median of. The engine is at most 34.4% of a frame's end-to-end p50 at the evaluation setting in the median cells. The rest is image decoding, preprocessing and the postprocess on the CPU, at torchvision's evaluation setting (score threshold 0.001, 91 classes), so the end-to-end time is set by the CPU, not the engine; the CPU clocks were not locked, so the end-to-end figures are measurements under the `schedutil` governor. The deploy-style column is each precision's `benchmark_deploy` log, the same frames with the postprocess the deployment-style block gives, keeping labels 1 at score threshold 0.5; no accuracy is measured at that setting.
<!-- summary:end -->

The deploy-style column gives latency only: accuracy is not measured at the deploy-style setting, and each row's person AP is at the evaluation setting.

<!-- stages:begin -->
Each cell is the median over the 3 judged runs of one stage's p50, from the `stages` each benchmark log records, in the order a frame runs them.

The `benchmark` logs, score threshold 0.001:

| Device and precision | Decode p50 (ms) | Preprocess p50 (ms) | Engine p50 (ms) | Postprocess p50 (ms) | End-to-end p50 (ms) |
|---|---|---|---|---|---|
| GPU, PyTorch FP32 (PyTorch baseline) | 6.73 | 1.98 | 30.32 | 47.72 | 88.22 |
| GPU, TensorRT FP32 (precision baseline) | 6.91 | 2.05 | 5.82 | 45.58 | 60.90 |
| GPU, TensorRT FP16 | 6.94 | 2.08 | 3.84 | 45.45 | 58.71 |
| GPU, TensorRT INT8 | 6.81 | 2.06 | 3.64 | 50.97 | 63.38 |

The `benchmark_deploy` logs, score threshold 0.5:

| Device and precision | Decode p50 (ms) | Preprocess p50 (ms) | Engine p50 (ms) | Postprocess p50 (ms) | End-to-end p50 (ms) |
|---|---|---|---|---|---|
| GPU, PyTorch FP32 (PyTorch baseline) | 6.04 | 1.38 | 30.35 | 3.20 | 41.08 |
| GPU, TensorRT FP32 (precision baseline) | 5.98 | 1.42 | 5.77 | 3.02 | 16.37 |
| GPU, TensorRT FP16 | 5.92 | 1.42 | 3.76 | 2.92 | 14.24 |
| GPU, TensorRT INT8 | 5.96 | 1.42 | 3.58 | 2.88 | 14.06 |

- A stage's p50 is the median of that stage's own times, so a row's stage p50s need not add up to its end-to-end p50; the stage means in each log do add up to its end-to-end mean, which the log check requires.
- Decode and preprocess run the same steps in both kinds, yet their times differ between them: in the `benchmark` logs against the `benchmark_deploy` logs, over the 3 runs and 4 precisions, decode p50 6.64-7.57 ms against 5.90-6.05 ms, each `benchmark` value above every deploy one; preprocess p50 1.93-2.10 ms against 1.36-1.43 ms, each `benchmark` value above every deploy one. In run6, FP16's decode p50 is 6.95 ms in its `benchmark` log and 5.90 ms in its `benchmark_deploy` log. The logs do not say why, so stage times are not summed across the two kinds.
<!-- stages:end -->

What these tables do not show:

- Which code made them is not this release's: every figure comes from logs written by the code at `8427133`, the parent of the 0.1.1 release commit `5a7847f`, and those logs hold summaries only, so their percentiles cannot be recomputed from committed data.
- How the judged runs were chosen was not fixed in advance: they were named after they completed, and the memory bound had been lowered from 6.5e9 to 6.0e9 bytes after attempts stopped on it; in 2 of the 3 judged runs, 8 and 9 of the 9 QUIET gates read below the earlier bound, so under it those gates would have failed their first try (Provenance, and "How the judged runs were chosen" below).
- A difference between precisions in end-to-end time: each run measures the precisions in one fixed order, and decode and preprocess, the same code in both log kinds, take longer in the `benchmark` logs than in the `benchmark_deploy` logs, so stage times depend on the job, and an end-to-end difference between precisions is not attributable to precision.
- An order between the TensorRT FP32 and FP16 rows' end-to-end p50s: between the 3 judged runs FP16's end-to-end p50 spans 58.50-62.18 ms, a spread of 3.68 ms against 2.2 ms between the two cells, and 3 runs do not order TensorRT FP32 and FP16 (FP16 is slower in run6 and faster in run7 and run8); INT8's end-to-end p50 is the highest of the three in each run. Run8's INT8 timing began at a one-minute load of 1.03.
- Accuracy at the deploy-style setting: by the code, the eval scores person AP only at torchvision's evaluation score threshold, 0.001, so a row's deploy-style latency and its AP come from two different settings.
- A PyTorch build made for this board: the PyTorch row runs the generic aarch64 wheel the pin names, which warns that it does not support this GPU, not NVIDIA's PyTorch build for Jetson.
- That no other process used the GPU: the logs' GPU-process count reads `UNREADABLE` on this board, so GPU exclusivity rests on the author's record (Provenance).
- That the evaluation matches torchvision's published figure for these weights: no all-class COCO mAP is reported, so person AP is not anchored to it (a `QUEUE.md` row, planned for 0.1.3).
- Why INT8 person AP differs between builds: each judged INT8 build calibrated afresh and wrote a byte-identical calibration cache, whose sha256 begins `d440b41a`, and the three scored 26.83 as printed (run6's AP differs in the fifth decimal); the six builds at `025171d` scored 26.74, and a build at `17a1ee2` scored 26.83, though `src/` and `manifests/` are the same at both commits (`git diff 17a1ee2 025171d -- src manifests` is empty) and both pin Pillow 12.3.0 (the judged runs and this release pin 13.0.0), and they did not record a cache sum, so why the two scores differ is not known.
- The board's identity from the logs: the logs' Jetson Linux release string reads `BOARD: generic`, and the board is named by the author's record.

A camera pipeline that hands the model raw frames would skip the JPEG decode stage and keep the preprocess, engine and postprocess stages; its own capture and conversion are not measured here, and the stage p50s cannot be subtracted from the end-to-end p50 to give its time, since a p50 of a sum is not the sum of the p50s.

In each judged run INT8's postprocess p50 is above FP16's in the `benchmark` logs, by 2.26, 4.18 and 7.55 ms in runs 6, 7 and 8, while its decode, preprocess and engine p50s are each within 0.22 ms of FP16's: INT8's higher end-to-end p50 is in the postprocess. Why is not settled; the INT8 note under [Results](#results) gives the hypothesis.

FP16 and INT8, as measured: INT8's engine p50 is lower than FP16's, 3.64 against 3.84 ms; its person AP is lower, 26.83 against 28.01; and their deploy-style end-to-end p50 ranges overlap, 14.00-14.21 against 14.12-14.37 ms.

## Measured conditions against a robot's

These are figures for a quieted board at the default CPU governor, `schedutil`, with the CPU clocks not locked, and the GPU clock governor at `performance`, at its 1020 MHz maximum in every sample (by the author's record it was not set by this repository); PyTorch ran with 6 threads (`torch_num_threads` in the logs), a `tegrastats` reader thread in the timed process read power nominally every 200 ms, and the clock reader ran in its own process: one measured job at a time, with the host's sampler also in its own process, on a quieted host in `MAXN_SUPER`, one image at a time, in benchmarks of 3000 timed iterations. The end-to-end p90 and p99 include the spread of decode and preprocessing times across the pool's images, not only timing jitter. Behaviour under load from other work, under sustained heat and in other power modes was not measured.

By the author's record, the board is an NVIDIA Jetson Orin Nano Super Developer Kit, NVIDIA part number 945-13766-0005-000: the Jetson Orin Nano 8 GB module with its heatsink and fan on NVIDIA's reference carrier board, powered by the supply that came with the kit. For the runs it sat, with the module's own fan fitted, in a Yahboom Jetson MINI CUBE NANO case (Yahboom SKU 6000301459), which has one cooling fan. The storage device was a Samsung 990 EVO 2 TB NVMe M.2 SSD under a be quiet! MC1 Pro passive cooler. The room temperature was 22 degrees Celsius; it was not logged. The temperatures in this repository are those of this board in this case. By the author's record, the fan was left in its automatic mode, and its mode and speed were not pinned or modified; the logs record neither.

Not measured, not provided. Each is a row in `QUEUE.md` that says what it needs:

- Precision, recall, F1 and AP by object size at the deploy-style score threshold of 0.5 (first in 0.1.3, a GPU evaluation run).
- Latency while other work loads the CPU or GPU.
- Sustained and thermal runs.
- Power modes other than `MAXN_SUPER`.
- Worst-case latency past the p99 the logs keep.
- A TensorRT benchmark process that does not load PyTorch, and the TensorRT processes' peak RSS without it.
- A library API.
- A camera input path.
- A ROS 2 node.
- Engine load time.
- Idle board power.
- JetPack 6.
- Board identity in the judged logs.

## Quickstart

On a Jetson Orin Nano Super on JetPack 7, with the system packages the [Quickstart](docs/quickstart.md) lists installed:

```sh
git clone https://github.com/ahmedhassan-eng/peddet-orin.git
cd peddet-orin
git checkout v0.1.2
export TORCH_HOME="$PWD/.cache/torch" PIP_CACHE_DIR="$PWD/.cache/pip" XDG_CACHE_HOME="$PWD/.cache/xdg"
export MPLCONFIGDIR="$PWD/.cache/mpl" CUDA_CACHE_PATH="$PWD/.cache/cuda"
python3.12 -m venv .venv --system-site-packages
. .venv/bin/activate
pip install --require-hashes -r constraints/jetson-orin.lock
pip install --no-deps --no-build-isolation -e .
```

Run the tests. `tests/network_guard.py` refuses an internet connection from the test process; it does not guard a subprocess a test starts or direct use of the C-level `_socket` module. On the Jetson, the GPU and TensorRT tests in `tests/test_gpu.py` run too, so the suite takes longer while it builds TensorRT engines. `PDORIN_REQUIRE_GPU=1` makes a GPU or TensorRT test that skips, for want of a CUDA device or TensorRT, fail the run instead:

```sh
PDORIN_REQUIRE_GPU=1 python -m pytest -rs
```

Run the tests before the commands below that write logs into runs/: the README table tests read runs/, so those tests can fail if run after them.

Then fetch the COCO images, check the GPU, export the network, build an FP16 engine and benchmark it:

```sh
python scripts/fetch_coco.py annotations
python scripts/fetch_coco.py val
python -m peddet_orin.gpu_check
python -m peddet_orin.export
python -m peddet_orin.engine_build --precision fp16
python -m peddet_orin.benchmark --precision fp16
```

In the judged runs an engine build took 110.8-111.3 s for TensorRT FP32, 234.7-235.9 s for FP16 and 553.7-556.4 s for INT8, by each build log's `build_seconds`. [Reproduce the results](docs/reproduce.md) gives every command.

This is version 0.1.2; its numbers are 0.1.1's, from the judged runs at commit `8427133`.

The judged runs were measured at commit `8427133`, and this release changes code since then: under `src/peddet_orin/`, `__init__.py`, `benchmark.py`, `engine_build.py`, `evaluate.py`, `export.py`, `gpu_check.py`, `model.py`, `postprocess.py` and `runlog.py`; under `scripts/`, `check_planted_defects.py`, `ci_local.sh`, `compare_logs.py`, `fetch_coco.py`, `generate_table.py`, `generate_tree.py`, `gpu_bounds.py`, `host/host_setup.py`, `host/quiet.py`, `recompute_ap.py` and `recompute_stats.py`; 35 files under `tests/`, 31 changed and 4 new; `.github/workflows/ci.yml`; and `pyproject.toml`, for the version, the description, the licence expression and the test extra. In `__init__.py`, `gpu_check.py`, `model.py` and `postprocess.py` only comments and docstrings changed. The changes leave the benchmark's timed loop, its `_iteration` and the eval's scoring unchanged apart from docstrings; they do change the samplers' start and stop, which run beside the timed loop, and this release's one pass read a different peak RSS (the note under Results). In detail: the benchmark's timed loop and its `_iteration`, and the eval's scoring functions, are unchanged apart from docstrings (the timed loop itself is unchanged; since 0.1.1 it runs inside try/finally blocks that release the samplers and the backend), as is the code they call, which a test compares with the same files at `8427133`, and `benchmark.py`, `evaluate.py`, `export.py` and `engine_build.py` change only what a log records and when a run refuses: the benchmark refuses a pool under 200 images and writes no log when it reads no power samples, and the export's ONNX check now fails on a NaN or infinite output. `CHANGELOG.md` lists each change. The judged logs were written by the code at `8427133`, so they lack the fields this release's code adds to a log: the raw side file, the input hashes, the eval's detections file, the ONNX sha256, the image pool count, the board model string and the reason an unread GPU-process count was not read.

The judged runs' host quieting was done by scripts outside this repository. `scripts/host/` holds generic equivalents of the QUIET gate, the sampler and the root setup, written after the judged runs; they are not the scripts that ran them, and no judged run's record comes from a run of them; the unquieted pass's sampler files (`runs-unquieted/`) were written by the shipped `quiet.py`. The generated blocks read only sampler records whose header names the as-run sampler's sha256 (beginning `aa30652b`) or the shipped `scripts/host/quiet.py`'s, pinned in `scripts/generate_table.py`; no other sampler's records are read. The as-run scripts are not published; each is named here by its sha256: the sampler `sysmon.sh`, which wrote each job's sampler file, `aa30652bf11859de67420a4e6b64f53cc9348254f03b8a5dea424b94ed2a93ce` (the pin above); the run script `run-repeat.sh`, which ran a run's jobs in one fixed order with a QUIET gate before each benchmark, `ced9908975872e1865a842840c0cd04a968c55efe3d7eb6699b8aa333937bf49`; and the GPU-job wrapper `gpu-job.sh`, which ran each job, one at a time, and started and stopped the sampler around it, `1ce17aa21f1f49c551943b4bf6eecd45318944478c30c00b7924c179fb178505`. Their files carry host-specific names and notes, so a reader cannot check a record against them: the sums name the scripts, they do not check them; the root setup block is not published either. [Reproduce](docs/reproduce.md) says what a re-measure needs.

Each QUIET gate was read before its job, not during it. Two of the twelve main-benchmark timing windows opened with the one-minute load at or above the gate's bound of 1.0: run6's TensorRT FP32 benchmark at 1.51 and run8's INT8 benchmark at 1.03. The 12 deploy-style timing windows opened at 0.27 to 0.78.

How the judged runs were chosen. No rule for choosing them was fixed before the runs. Six complete runs came first: runs 1 and 2 on 2026-11-14 at `025171d`, whose gates checked the host's units and load, not swap or memory; runs 3, 4 and 5 on 2026-11-15 at `025171d`, which measured code this release no longer runs (the INT8 engine built without the FP16 flag, and the full-frame image check inside the timed loop), and which 0.1.1's changelog first named as its judged runs, before runs 6, 7 and 8 replaced them and 0.1.1 was published; and the 2026-11-17 run 6 (`runs-attempts/run6-window1/`) at `8ce8f5c`, whose `src/` equals `8427133`'s, which ran 10 of the judged runs' 17 jobs and completed alone when run 7 did not start. Runs 6, 7 and 8 on 2026-11-18 at `8427133` were the first three runs at one commit, after those changes, in which all three completed with every QUIET gate passing; the author named them the judged runs after they completed, and no run of that window was left out. The other complete runs' figures are under Provenance; their logs are in `runs-superseded/`, `runs-attempts/run1/`, `runs-attempts/run2/` and `runs-attempts/run6-window1/`. No rule for the memory bound was fixed in advance either: it was lowered from 6.5e9 to 6.0e9 bytes on 2026-11-15, after five attempts had stopped on it: four on memory alone, at the root setup block's own memory check before the run script started, and run99 on memory and swap, at its first QUIET gate. The superseded runs 3, 4 and 5 each had gates below the earlier bound too, 1, 3 and 4 of their 4 gates, by the `mem_available_kb` of their QUIET lines.

## What this shows and does not show

It shows, for one board and one model, the median accuracy, latency, power and memory of three judged runs at one commit, with every figure computed from the summary fields of a committed run log (the judged runs' raw per-frame samples are not committed). It does not show how another board, model, input size or clock setting would perform, it is not a sustained-throughput or multi-stream test, and it is not a validation for any deployment.

Responsible use: this measures a pretrained COCO person detector on one board; it is not a tested product. It is not meant for surveillance or for monitoring people without their consent. Its accuracy was not measured across age, skin tone, body type, clothing, pose or disability. It misses people and reports false detections, at rates the AP figures only summarise. Its output is not fit for safety- or security-critical use, or for decisions about individuals.

More: [Limitations](docs/limitations.md), [Hardware and software](docs/hardware-and-software.md), [Quickstart](docs/quickstart.md), [Reproduce the results](docs/reproduce.md), [Data, weights and licences](docs/data-and-licences.md) and the [judged window's rule](docs/judged-window-rule.md), as amended, with its outcome: it did not select the published runs, and no window under it produced data.

## Results

The end-to-end columns time a whole frame: decoded, preprocessed, run and postprocessed, and the CPU steps take most of it. Their postprocess is torchvision's evaluation setting, a score threshold of 0.001 over all 91 class columns, which keeps far more candidates than a detector deployed for people would; the deployment-style benchmark below times a person-only setting, and no accuracy is measured at that setting. The engine columns time the inference backend alone: the TensorRT engine, or the PyTorch network in the PyTorch FP32 row; the board never ran a frame at the engine FPS.

Latencies are milliseconds, at batch size 1. "Engine" covers inference, including the copies to and from device memory. "End-to-end" adds image decoding, preprocessing and postprocessing. FPS is 1 / mean latency over the serial batch-1 iterations, not a sustained throughput with several requests in flight. Power is the mean of the module's input power (tegrastats VDD_IN), which does not include the carrier board's own loads, over the whole timed loop, which ran at the end-to-end rate, so it sits with the end-to-end columns: energy per frame is each run's power divided by its end-to-end FPS, and the board never ran at the engine FPS while power was read. The energy cell is the median of those per-run figures, so the displayed power divided by the displayed FPS need not equal it. Each run builds its own engines, so each TensorRT row's figures come from three builds whose sizes differ even at one flag set (TensorRT FP32 15056116-15067292 bytes, FP16 8412724-8482108, INT8 6071876-6179412), and each of the three INT8 builds calibrated afresh and wrote the same calibration cache, whose sha256 begins `d440b41a`. The CPU clocks were not locked: the end-to-end figures were measured under the `schedutil` governor, and Limitations gives what the CPU clock samples show. The PyTorch FP32 row is the PyTorch baseline: the same network in PyTorch. The TensorRT FP32 row is the precision baseline: the same TensorRT runtime and ONNX graph as FP16 and INT8, built with neither reduced-precision flag and with TF32 cleared. FP16 and INT8 differ from it by their reduced-precision flags, and with them TensorRT may choose other tactics, layers it keeps out of FP16 or INT8 may run in TF32, and the INT8 Q/DQ fallback, used only when TensorRT's calibrated build returns no engine, builds from another graph, so the difference is not precision alone. The builder flags each TensorRT build sets, as every build log from 0.1.1 on records them in `builder_flags`: FP16 sets FP16 and TF32; INT8 sets FP16, INT8 and TF32; TensorRT FP32 sets none. Every judged INT8 build log records the flags FP16, INT8 and TF32. All precisions use the same postprocess, which the end-to-end time includes: torchvision's settings for this model, a score threshold of 0.001, the top 300 candidates per class, NMS at IoU 0.55 and at most 300 detections per image, over all 91 class columns, run on the CPU. Each benchmark pools three timed repeats of its loop, and the notes give the range of the per-repeat medians. Each repeat times 1000 iterations, after 50 untimed warm-up iterations, so each percentile pools 3000 samples; the images are the first 200 val2017 images in file-name order, taken by 3000 draws with replacement from that pool, seeded with 7, so every run times the same image sequence. The warm-up runs once per benchmark, then the board is sampled idle for 3.0 s, the baseline of the System RAM rise and of the GPU busy before timing (its power is not reported), then the three repeats run; there is no warm-up between repeats. The pool size and order are fixed in `src/peddet_orin/benchmark.py` (`IMAGE_POOL_SIZE` and a sorted file list) and are not written into the judged logs, which record the seed; logs written from the 0.1.1 release commit on also record the pool count and the sha256 of the image names. Each percentile is NumPy's `percentile` with its default linear interpolation, computed by the run's logger from samples the judged logs do not keep, so the published percentiles cannot be recomputed from them. Every run benchmarks the precisions in one fixed order, the PyTorch baseline first; the order is not randomised, so an order effect is not separated from a difference between precisions; counterbalancing the order is listed in `QUEUE.md`. The timed loop holds one `perf_counter` call between decode and preprocess, to time each stage; the judged runs' benchmark logs record those stage times. Accuracy is person AP on the 5000 COCO val2017 images, from pycocotools with `catIds=[1]`.

<!-- results:begin -->
| Device and precision | Engine p50/p90/p99 (ms) | Engine-only bound FPS (1 / engine mean latency) | End-to-end p50/p90/p99 (ms) | End-to-end FPS | Avg power VDD_IN (W) | End-to-end energy per frame (J) | Peak process RSS (MiB) | Person AP@[.5:.95] | Person AP50 | INT8 path |
|---|---|---|---|---|---|---|---|---|---|---|
| GPU, PyTorch FP32 (PyTorch baseline) | 30.3 / 30.9 / 32.5 | 32.9 | 88.2 / 101.4 / 109.4 | 11.4 | 7.5 | 0.655 | 1151 | 28.01 | 49.50 | - |
| GPU, TensorRT FP32 (precision baseline) | 5.8 / 5.9 / 6.0 | 171.5 | 60.9 / 73.5 / 81.3 | 16.6 | 7.3 | 0.443 | 1154 | 28.01 | 49.50 | - |
| GPU, TensorRT FP16 | 3.8 / 3.9 / 4.0 | 260.4 | 58.7 / 71.3 / 78.4 | 17.2 | 7.1 | 0.412 | 1148 | 28.01 | 49.49 | - |
| GPU, TensorRT INT8 | 3.6 / 3.7 / 3.8 | 274.2 | 63.4 / 76.1 / 82.8 | 16.0 | 7.0 | 0.439 | 1057 | 26.83 | 48.15 | IInt8EntropyCalibrator2 |

- Each cell is the median over the n = 3 quieted runs in `runs-repeat/` (run6, run7, run8), this release's count; 0.2.0 plans 5 or more runs.
- The judged runs were made at commit `8427133` with package version 0.1.1, as their logs record.
- Memory, swap and temperature are recorded for the judged runs and the superseded runs 3-5, over each whole benchmark job, warm-up included; sampler files are also kept, not tabulated, for run3-attempt2, run6-window1, the trial's first attempt and the unquieted pass (`runs-unquieted/pass1/sysmon/`); the earlier run in `runs/` has no such record.
- INT8 person AP differs from FP16 by -1.18 points.
- INT8 person AP is 26.83 in each of the 3 judged runs, 26.74 in each of the 3 superseded runs at `025171d` and 26.83 in the earlier run; each run builds its own INT8 engine, so each score comes from a separate build. Why the superseded runs score differently from the judged runs is not known. The attempts' own INT8 builds scored 26.74 in `runs-attempts/run1/` at `025171d`, 26.74 in `runs-attempts/run2/` at `025171d`, 26.74 in `runs-attempts/run3-attempt2/` at `025171d`, 26.83 in `runs-attempts/run6-window1/` at `8ce8f5c`.
- The judged runs' power mode, as `nvpmodel -q` reported it: `NV Power Mode: MAXN_SUPER 2`.
- FP32 min-max over the 3 runs: ap 28.01-28.01, ap50 49.50-49.50, engine_p50_ms 30.04-30.66, end_to_end_p50_ms 85.62-89.21, avg_power_w 7.46-7.49.
- TensorRT FP32 min-max over the 3 runs: ap 28.01-28.01, ap50 49.50-49.50, engine_p50_ms 5.79-5.85, end_to_end_p50_ms 60.47-62.46, avg_power_w 7.31-7.34.
- FP16 min-max over the 3 runs: ap 28.00-28.01, ap50 49.48-49.52, engine_p50_ms 3.83-3.86, end_to_end_p50_ms 58.50-62.18, avg_power_w 7.06-7.08.
- INT8 min-max over the 3 runs: ap 26.83-26.83, ap50 48.14-48.15, engine_p50_ms 3.63-3.65, end_to_end_p50_ms 62.11-65.67, avg_power_w 7.01-7.03.
- These are the 3 judged runs only; other complete runs fall outside some of these ranges (Provenance).
- run6: FP32 benchmark: power mode `NV Power Mode: MAXN_SUPER 2`, GPU clock governor `performance`, at max 1020 MHz in 1310 of 1310 samples; CPU clocks policy0 governor `schedutil`, at max 1728 MHz in 1299 of 1310 samples; policy4 governor `schedutil`, at max 1728 MHz in 7 of 1310 samples, one-minute CPU load before timing: 0.42, GPU busy before timing: 0%, other GPU processes: UNREADABLE.
- run6: FP32 p50 across repeats: engine 30.30-30.34 ms over 3 repeats, end-to-end 87.94-88.50 ms over 3 repeats.
- run6: TensorRT FP32 benchmark: power mode `NV Power Mode: MAXN_SUPER 2`, GPU clock governor `performance`, at max 1020 MHz in 907 of 907 samples; CPU clocks policy0 governor `schedutil`, at max 1728 MHz in 901 of 907 samples; policy4 governor `schedutil`, at max 1728 MHz in 5 of 907 samples, one-minute CPU load before timing: 1.51, GPU busy before timing: 0%, other GPU processes: UNREADABLE.
- run6: TensorRT FP32 p50 across repeats: engine 5.85-5.85 ms over 3 repeats, end-to-end 60.17-60.95 ms over 3 repeats.
- run6: FP16 benchmark: power mode `NV Power Mode: MAXN_SUPER 2`, GPU clock governor `performance`, at max 1020 MHz in 930 of 930 samples; CPU clocks policy0 governor `schedutil`, at max 1728 MHz in 921 of 930 samples; policy4 governor `schedutil`, at max 1728 MHz in 11 of 930 samples, one-minute CPU load before timing: 0.32, GPU busy before timing: 0%, other GPU processes: UNREADABLE.
- run6: FP16 p50 across repeats: engine 3.83-3.84 ms over 3 repeats, end-to-end 61.73-62.64 ms over 3 repeats.
- run6: INT8 benchmark: power mode `NV Power Mode: MAXN_SUPER 2`, GPU clock governor `performance`, at max 1020 MHz in 942 of 942 samples; CPU clocks policy0 governor `schedutil`, at max 1728 MHz in 938 of 942 samples; policy4 governor `schedutil`, at max 1728 MHz in 2 of 942 samples, one-minute CPU load before timing: 0.41, GPU busy before timing: 0%, other GPU processes: UNREADABLE.
- run6: INT8 p50 across repeats: engine 3.64-3.65 ms over 3 repeats, end-to-end 63.01-63.65 ms over 3 repeats.
- run6: PyTorch GPU check: usable True, device compute capability 8.7, wheel slices sm_80, sm_90, sm_100, sm_110, sm_120. PyTorch emitted an unsupported-GPU warning at first CUDA use: "Found GPU0 Orin which is of compute capability (CC) 8.7."; the benchmark's PyTorch backend turns TF32 off for cuDNN and matmul when it is built, and the GPU check process set both flags itself and read back cudnn.allow_tf32 False and cuda.matmul.allow_tf32 False; the eval and benchmark logs record neither flag.
- run7: FP32 benchmark: power mode `NV Power Mode: MAXN_SUPER 2`, GPU clock governor `performance`, at max 1020 MHz in 1328 of 1328 samples; CPU clocks policy0 governor `schedutil`, at max 1728 MHz in 1310 of 1328 samples; policy4 governor `schedutil`, at max 1728 MHz in 14 of 1328 samples, one-minute CPU load before timing: 0.69, GPU busy before timing: 0%, other GPU processes: UNREADABLE.
- run7: FP32 p50 across repeats: engine 30.63-30.69 ms over 3 repeats, end-to-end 88.97-89.52 ms over 3 repeats.
- run7: TensorRT FP32 benchmark: power mode `NV Power Mode: MAXN_SUPER 2`, GPU clock governor `performance`, at max 1020 MHz in 910 of 910 samples; CPU clocks policy0 governor `schedutil`, at max 1728 MHz in 901 of 910 samples; policy4 governor `schedutil`, at max 1728 MHz in 11 of 910 samples, one-minute CPU load before timing: 0.87, GPU busy before timing: 0%, other GPU processes: UNREADABLE.
- run7: TensorRT FP32 p50 across repeats: engine 5.82-5.83 ms over 3 repeats, end-to-end 60.55-61.09 ms over 3 repeats.
- run7: FP16 benchmark: power mode `NV Power Mode: MAXN_SUPER 2`, GPU clock governor `performance`, at max 1020 MHz in 876 of 876 samples; CPU clocks policy0 governor `schedutil`, at max 1728 MHz in 873 of 876 samples; policy4 governor `schedutil`, at max 1728 MHz in 3 of 876 samples, one-minute CPU load before timing: 0.49, GPU busy before timing: 0%, other GPU processes: UNREADABLE.
- run7: FP16 p50 across repeats: engine 3.85-3.86 ms over 3 repeats, end-to-end 58.13-58.84 ms over 3 repeats.
- run7: INT8 benchmark: power mode `NV Power Mode: MAXN_SUPER 2`, GPU clock governor `performance`, at max 1020 MHz in 923 of 923 samples; CPU clocks policy0 governor `schedutil`, at max 1728 MHz in 921 of 923 samples; policy4 governor `schedutil`, at max 1728 MHz in 2 of 923 samples, one-minute CPU load before timing: 0.29, GPU busy before timing: 0%, other GPU processes: UNREADABLE.
- run7: INT8 p50 across repeats: engine 3.64-3.64 ms over 3 repeats, end-to-end 61.91-62.21 ms over 3 repeats.
- run7: PyTorch GPU check: usable True, device compute capability 8.7, wheel slices sm_80, sm_90, sm_100, sm_110, sm_120. PyTorch emitted an unsupported-GPU warning at first CUDA use: "Found GPU0 Orin which is of compute capability (CC) 8.7."; the benchmark's PyTorch backend turns TF32 off for cuDNN and matmul when it is built, and the GPU check process set both flags itself and read back cudnn.allow_tf32 False and cuda.matmul.allow_tf32 False; the eval and benchmark logs record neither flag.
- run8: FP32 benchmark: power mode `NV Power Mode: MAXN_SUPER 2`, GPU clock governor `performance`, at max 1020 MHz in 1275 of 1275 samples; CPU clocks policy0 governor `schedutil`, at max 1728 MHz in 1268 of 1275 samples; policy4 governor `schedutil`, at max 1728 MHz in 6 of 1275 samples, one-minute CPU load before timing: 0.30, GPU busy before timing: 0%, other GPU processes: UNREADABLE.
- run8: FP32 p50 across repeats: engine 29.99-30.10 ms over 3 repeats, end-to-end 85.14-86.02 ms over 3 repeats.
- run8: TensorRT FP32 benchmark: power mode `NV Power Mode: MAXN_SUPER 2`, GPU clock governor `performance`, at max 1020 MHz in 931 of 931 samples; CPU clocks policy0 governor `schedutil`, at max 1728 MHz in 929 of 931 samples; policy4 governor `schedutil`, at max 1728 MHz in 2 of 931 samples, one-minute CPU load before timing: 0.29, GPU busy before timing: 0%, other GPU processes: UNREADABLE.
- run8: TensorRT FP32 p50 across repeats: engine 5.78-5.79 ms over 3 repeats, end-to-end 62.26-62.60 ms over 3 repeats.
- run8: FP16 benchmark: power mode `NV Power Mode: MAXN_SUPER 2`, GPU clock governor `performance`, at max 1020 MHz in 874 of 874 samples; CPU clocks policy0 governor `schedutil`, at max 1728 MHz in 874 of 874 samples; policy4 governor `schedutil`, at max 1728 MHz in 1 of 874 samples, one-minute CPU load before timing: 0.54, GPU busy before timing: 0%, other GPU processes: UNREADABLE.
- run8: FP16 p50 across repeats: engine 3.82-3.83 ms over 3 repeats, end-to-end 58.43-58.89 ms over 3 repeats.
- run8: INT8 benchmark: power mode `NV Power Mode: MAXN_SUPER 2`, GPU clock governor `performance`, at max 1020 MHz in 973 of 973 samples; CPU clocks policy0 governor `schedutil`, at max 1728 MHz in 960 of 973 samples; policy4 governor `schedutil`, at max 1728 MHz in 15 of 973 samples, one-minute CPU load before timing: 1.03, GPU busy before timing: 0%, other GPU processes: UNREADABLE.
- run8: INT8 p50 across repeats: engine 3.63-3.63 ms over 3 repeats, end-to-end 65.61-65.78 ms over 3 repeats.
- run8: PyTorch GPU check: usable True, device compute capability 8.7, wheel slices sm_80, sm_90, sm_100, sm_110, sm_120. PyTorch emitted an unsupported-GPU warning at first CUDA use: "Found GPU0 Orin which is of compute capability (CC) 8.7."; the benchmark's PyTorch backend turns TF32 off for cuDNN and matmul when it is built, and the GPU check process set both flags itself and read back cudnn.allow_tf32 False and cuda.matmul.allow_tf32 False; the eval and benchmark logs record neither flag.
<!-- results:end -->

The peak RSS column is from the judged runs at `8427133`. This release's one unquieted pass (`runs-unquieted/pass1/`) read 1230.7, 1186.1, 1306.7 and 1214.6 MiB for PyTorch FP32, TensorRT FP32, FP16 and INT8, 2.8% to 14.9% above it, on a host that was swapping; the cause of the difference is not known (`QUEUE.md`).

A second, deployment-style benchmark runs the same timed loop with a postprocess that keeps the person class only, COCO category 1, at one fixed score threshold of 0.5: a fixed midpoint; the author's record is that it was set before any deployment-style run and not tuned on the results, and no recall or AP is reported at this threshold. Its other settings are torchvision's. It writes its own log kind, `benchmark_deploy`, which the results table and R-11 never use. Each judged run carries a `benchmark_deploy` log for each of the four precisions.

<!-- deploy:begin -->
Each cell is the median over the 3 judged runs, from the `benchmark_deploy` logs, which the results table and R-11 never use.

| Device and precision | End-to-end p50/p90/p99 (ms) | End-to-end FPS | Avg power VDD_IN (W) | End-to-end energy per frame (J) | Postprocess p50 (ms) | Main benchmark postprocess p50 (ms) |
|---|---|---|---|---|---|---|
| GPU, PyTorch FP32 (PyTorch baseline) | 41.1 / 43.2 / 45.5 | 24.3 | 8.3 | 0.342 | 3.20 | 47.72 |
| GPU, TensorRT FP32 (precision baseline) | 16.4 / 18.7 / 21.5 | 61.0 | 8.9 | 0.145 | 3.02 | 45.58 |
| GPU, TensorRT FP16 | 14.2 / 16.6 / 19.4 | 69.9 | 8.0 | 0.114 | 2.92 | 45.45 |
| GPU, TensorRT INT8 | 14.1 / 16.3 / 19.2 | 70.9 | 7.8 | 0.110 | 2.88 | 50.97 |

- Postprocess, as the logs record it: labels kept 1 (COCO category 1, person), score threshold 0.5, NMS IoU threshold 0.55, top-k 300 per class, at most 300 detections per image, over 91 classes. The score threshold is a fixed midpoint; the author's record is that it was set before any deployment-style run and not tuned on the results. The other settings are the main benchmark's of the same precision.
- Only end-to-end figures and the postprocess stage are shown: the postprocess runs after the engine, whose time the results table gives. The main benchmark's postprocess p50, from its own log, stands beside the deploy run's. No recall or AP is reported at this threshold.
- Each deployment-style log ran with the runtime and iteration counts of the main benchmark of its precision, which the script checks. The gate and sampler tables below list the deployment-style jobs' gates and samples beside the main jobs'.
- PyTorch FP32 deploy end-to-end p50 across repeats: 39.68-41.20 ms over 9 repeats of the 3 judged runs.
- TensorRT FP32 deploy end-to-end p50 across repeats: 16.11-16.47 ms over 9 repeats of the 3 judged runs.
- FP16 deploy end-to-end p50 across repeats: 14.12-14.37 ms over 9 repeats of the 3 judged runs.
- INT8 deploy end-to-end p50 across repeats: 14.00-14.21 ms over 9 repeats of the 3 judged runs.
- FP16 and INT8 deploy end-to-end p50 ranges overlap (14.12-14.37 ms vs 14.00-14.21 ms), so their order is not settled by these runs.
<!-- deploy:end -->

The PyTorch FP32 row runs PyTorch on the GPU with TF32 turned off for cuDNN and matmul: the benchmark's PyTorch backend turns both off when it is built, and the GPU check process set both itself and read them back as False in every judged run, as the notes show; the eval and benchmark logs record neither flag. On this board a numerical test cannot tell TF32 from FP32: by the author's record of one board run of `scripts/gpu_bounds.py` before its TF32 line was dropped (the log's sha256 begins `0fb14a18dc74f700`, as the bounds' comments in `tests/test_gpu.py` cite), the seeded network's relative error against the CPU was 1.13e-5 with TF32 on and 1.35e-5 with it off. So the flags are the record that TF32 was off, the test that was meant to show it is dropped, and `QUEUE.md` lists a check that can fail. By the author's record, the GPU suite, the 14 tests in `tests/test_gpu.py` (its 8 GPU tests and 6 CPU-only cases), passed on the board with 0 skipped on 2026-11-28 (14 passed in 1550.62 s), at the unquieted pass's commit, whose `src/` tree and `tests/test_gpu.py` are this release's by the author's record (`git rev-parse v0.1.2:src` gives `aa91e987cba62529bf7da652f4fd2bc7ee810e8c`, and `git rev-parse v0.1.2:tests/test_gpu.py` gives `3d51294af468bc254204c17ffa775618bfe26806`), and the GPU bounds were measured three times, with INT8 cosines of 0.917264, 0.917473 and 0.917557; those logs are not in this repository. Each INT8 cosine is the lowest cosine similarity, over the outputs, between an INT8 engine and a TensorRT FP32 engine built from the tests' seeded, unweighted network, the INT8 one calibrated on synthetic images, on the tests' seeded batch (`scripts/gpu_bounds.py`, `tests/test_gpu.py`); it does not measure the COCO-weighted model, and why it sits near 0.917 is not known. PyTorch warns on first CUDA use that its published 2.14.1+cu130 wheels do not support this board's compute capability, 8.7; the summary quotes the warning's line that says no published build supports this GPU; the notes quote its first line; the `gpu_check` log holds all of it, and the code does not hide it. Which kernel image the driver runs is not reported. `python -m peddet_orin.gpu_check` decides by running whether the GPU build is usable: it compares a matmul and NMS against the CPU, and `tests/test_gpu.py` compares a full forward pass.

Peak process RSS is each benchmark process's own. Every benchmark process loads the PyTorch detector, the TensorRT ones included, to take its postprocess settings (`src/peddet_orin/benchmark.py`), so the TensorRT rows' RSS includes the PyTorch model. Peak process RSS does not fully capture memory allocated on the device. System RAM rise, the highest system-wide RAM during timing minus the mean over the 3 s just before timing, is in the logs but not in the table: it includes any other activity on the board and does not reproduce between runs.

<!-- int8:begin -->
Over the median of the 3 quieted runs, the INT8 engine p50 is lower than FP16's, 3.64 against 3.84 ms, and its end-to-end p50 is higher than FP16's, 63.38 against 58.71 ms; the notes give each run's own figures. The FP16 engine p50 is 6.5% of its end-to-end p50; the rest is image decoding, preprocessing and postprocessing on the CPU. INT8 yields more person detections after NMS on val2017 than FP16, 398824 against 364926, the medians of the judged runs' `detections` counts in the eval logs. Whether more detections give the postprocess more work during the benchmark is a hypothesis: no profile here separates it from run-to-run variation, and those counts are from the eval over all of val2017, while the benchmark times the first 200 of its images by name (`IMAGE_POOL_SIZE` in `benchmark.py`), whose detection counts no log records. R-11 cannot order INT8 and FP16: the engine p50 tolerance, 10%, is wider than their 5.5% difference, computed from the rounded figures shown as the slower over the faster and the end-to-end p50 tolerance, 15%, is wider than their 8.0% difference, computed from the rounded figures shown as the slower over the faster, so a re-measure within the tolerances does not confirm which of the two is faster.
<!-- int8:end -->

Across the 3 judged runs, the per-repeat end-to-end p50s of the three TensorRT rows overlap pairwise (FP16 58.13-62.64 ms, TensorRT FP32 60.17-62.60 ms, INT8 61.91-65.78 ms), so the order of their end-to-end columns can change between runs; within each run FP16's is below INT8's. Energy per frame is one figure per run, and the table gives no range for it.

## Judged runs

How the median in [Results](#results) was judged, with the gate, memory, swap, temperature and sampler records of each judged run, all generated from the logs and host records in `runs-repeat/` by `scripts/generate_table.py`, which also writes a few fixed sentences of its own. By the author's record, each gate line records 3 scheduled jobs allowed by name.

<!-- repeats:begin -->
R-11 checks that the 3 quieted runs run6, run7, run8 in `runs-repeat/`, at commit `8427133`, agree with their median: a metric is IN when every judged run is within its tolerance of the median, and OUT otherwise. Each run is part of the median it is judged against, so this is the judged runs' consistency, not a re-measure from a fresh clone; `scripts/compare_logs.py` checks a re-measure against the same median and tolerances. The tolerances are the `PRD.md` values in `scripts/compare_logs.py`, unchanged. The spread comes from 3 runs on one board, which is not a population. avg_power_w is the module's input power (tegrastats VDD_IN), which does not include the carrier board's own loads. The earlier run in `runs/`, at `17a1ee2`, gave 0.1.0's table without the quieting; it is shown apart with the deviation from the median, an uncontrolled before-and-after difference that also takes in code and library changes, and not judged.

Each judged run's QUIET gate ran at its start and before each benchmark, after a settle; each gate passed on the try shown, and its passing line records: 0 scheduled jobs or path units active other than the ones allowed by name, 0 other processes over their CPU budget or not allowed, 0 of the 3 watched host services active (2 of the host's job services and the window's own release), 0 kB of swap used, 0 pages swapped out during the settle; 3 scheduled jobs allowed by name; load1 below 1.0; available memory at least 5859375 kB.
2 of the 3 judged runs had a gate below the earlier attempts' bound of 6.5e9 bytes, 6347657 kB, and would have failed their first try under it.

| Run | Gate | Try | load1 | Available memory (kB) |
|---|---|---|---|---|
| run6 | start | 1 | 0.35 | 6576500 |
| run6 | bench_fp32 | 1 | 0.17 | 6413556 |
| run6 | bench_fp16 | 1 | 0.23 | 6415120 |
| run6 | bench_int8 | 1 | 0.24 | 6411324 |
| run6 | bench_fp32-trt | 1 | 0.55 | 6408572 |
| run6 | bench_deploy_fp32 | 1 | 0.23 | 6406120 |
| run6 | bench_deploy_fp16 | 1 | 0.15 | 6424148 |
| run6 | bench_deploy_int8 | 1 | 0.17 | 6416548 |
| run6 | bench_deploy_fp32-trt | 1 | 0.78 | 6411680 |
| run7 | start | 1 | 0.04 | 6412132 |
| run7 | bench_fp32 | 1 | 0.61 | 6297200 |
| run7 | bench_fp16 | 1 | 0.21 | 6295388 |
| run7 | bench_int8 | 1 | 0.19 | 6289976 |
| run7 | bench_fp32-trt | 1 | 0.22 | 6294948 |
| run7 | bench_deploy_fp32 | 1 | 0.20 | 6295604 |
| run7 | bench_deploy_fp16 | 1 | 0.25 | 6294052 |
| run7 | bench_deploy_int8 | 1 | 0.55 | 6299944 |
| run7 | bench_deploy_fp32-trt | 1 | 0.32 | 6302068 |
| run8 | start | 1 | 0.14 | 6293360 |
| run8 | bench_fp32 | 1 | 0.20 | 6326300 |
| run8 | bench_fp16 | 1 | 0.30 | 6332076 |
| run8 | bench_int8 | 1 | 0.56 | 6331516 |
| run8 | bench_fp32-trt | 1 | 0.19 | 6327948 |
| run8 | bench_deploy_fp32 | 1 | 0.26 | 6322816 |
| run8 | bench_deploy_fp16 | 1 | 0.25 | 6321732 |
| run8 | bench_deploy_int8 | 1 | 0.33 | 6326624 |
| run8 | bench_deploy_fp32-trt | 1 | 0.26 | 6328736 |

- run6: quieted, every QUIET gate passed; one-minute CPU load before each main benchmark's timing 0.32-1.51.
- run7: quieted, every QUIET gate passed; one-minute CPU load before each main benchmark's timing 0.29-0.87.
- run8: quieted, every QUIET gate passed; one-minute CPU load before each main benchmark's timing 0.29-1.03.
- earlier run (`runs/`): not quieted, load before every benchmark at or above the QUIET gate's 1.0; one-minute CPU load before each main benchmark's timing 3.85-5.54.

| Metric | Precision | Median | run6 | run7 | run8 | Min-max | Spread | Tolerance | R-11 | earlier run |
|---|---|---|---|---|---|---|---|---|---|---|
| ap | FP32 | 28.01 | 28.01 | 28.01 | 28.01 | 28.01-28.01 | 0.00 | 0.10 | IN | 28.01 (0.00) |
| ap50 | FP32 | 49.50 | 49.50 | 49.50 | 49.50 | 49.50-49.50 | 0.00 | 0.10 | IN | 49.50 (0.00) |
| ap | TensorRT FP32 | 28.01 | 28.01 | 28.01 | 28.01 | 28.01-28.01 | 0.00 | 0.10 | IN | missing |
| ap50 | TensorRT FP32 | 49.50 | 49.50 | 49.50 | 49.50 | 49.50-49.50 | 0.00 | 0.10 | IN | missing |
| ap | FP16 | 28.01 | 28.00 | 28.01 | 28.01 | 28.00-28.01 | 0.01 | 0.10 | IN | 28.00 (-0.01) |
| ap50 | FP16 | 49.49 | 49.48 | 49.52 | 49.49 | 49.48-49.52 | 0.04 | 0.10 | IN | 49.48 (-0.01) |
| ap | INT8 | 26.83 | 26.83 | 26.83 | 26.83 | 26.83-26.83 | 0.00 | 0.50 | IN | 26.83 (0.00) |
| ap50 | INT8 | 48.15 | 48.14 | 48.15 | 48.15 | 48.14-48.15 | 0.01 | 0.50 | IN | 48.15 (0.00) |
| engine_p50_ms | FP32 | 30.32 | 30.32 | 30.66 | 30.04 | 30.04-30.66 | 0.62 | 10% | IN | 30.31 (0.0%) |
| end_to_end_p50_ms | FP32 | 88.22 | 88.22 | 89.21 | 85.62 | 85.62-89.21 | 3.59 | 15% | IN | 96.61 (+9.5%) |
| avg_power_w | FP32 | 7.47 | 7.47 | 7.46 | 7.49 | 7.46-7.49 | 0.03 | 10% | IN | 8.63 (+15.5%) |
| engine_p50_ms | TensorRT FP32 | 5.82 | 5.85 | 5.82 | 5.79 | 5.79-5.85 | 0.06 | 10% | IN | missing |
| end_to_end_p50_ms | TensorRT FP32 | 60.90 | 60.47 | 60.90 | 62.46 | 60.47-62.46 | 1.99 | 15% | IN | missing |
| avg_power_w | TensorRT FP32 | 7.33 | 7.33 | 7.34 | 7.31 | 7.31-7.34 | 0.03 | 10% | IN | missing |
| engine_p50_ms | FP16 | 3.84 | 3.84 | 3.86 | 3.83 | 3.83-3.86 | 0.03 | 10% | IN | 3.88 (+1.1%) |
| end_to_end_p50_ms | FP16 | 58.71 | 62.18 | 58.50 | 58.71 | 58.50-62.18 | 3.68 | 15% | IN | 75.13 (+28.0%) |
| avg_power_w | FP16 | 7.08 | 7.06 | 7.08 | 7.08 | 7.06-7.08 | 0.02 | 10% | IN | 8.75 (+23.6%) |
| engine_p50_ms | INT8 | 3.64 | 3.65 | 3.64 | 3.63 | 3.63-3.65 | 0.02 | 10% | IN | 3.69 (+1.4%) |
| end_to_end_p50_ms | INT8 | 63.38 | 63.38 | 62.11 | 65.67 | 62.11-65.67 | 3.56 | 15% | IN | 78.33 (+23.6%) |
| avg_power_w | INT8 | 7.01 | 7.01 | 7.03 | 7.01 | 7.01-7.03 | 0.02 | 10% | IN | 8.66 (+23.5%) |

Every quieted run lies within R-11's tolerance of the median above; the median is one of the three runs, so this reports how far they spread, not a pass.

Each judged run's state before any measurement, from the first sample of its first GPU job:

- run6 first sample, 2026-11-18T09:37:29Z: available memory 6411 MiB, swap used 0 kB, temperatures (C) cpu-thermal 51.4, gpu-thermal 51.8, soc0-thermal 50.8, soc1-thermal 51.8, soc2-thermal 50.1, tj-thermal 51.8.
- run7 first sample, 2026-11-18T10:59:43Z: available memory 6249 MiB, swap used 0 kB, temperatures (C) cpu-thermal 52.1, gpu-thermal 52.4, soc0-thermal 51.6, soc1-thermal 52.6, soc2-thermal 50.8, tj-thermal 52.6.
- run8 first sample, 2026-11-18T12:21:30Z: available memory 6139 MiB, swap used 0 kB, temperatures (C) cpu-thermal 51.7, gpu-thermal 52.3, soc0-thermal 51.4, soc1-thermal 52.4, soc2-thermal 50.8, tj-thermal 52.5.

Memory, swap and temperature of each judged run's main benchmark jobs, sampled about every 1 s, with one more sample at the job's end, by the host's sampler script, a separate process, over the whole job, warm-up included; runs shown apart had no sampler. The thermal zones are the ones whose readings the records hold: cpu-thermal, gpu-thermal, soc0-thermal, soc1-thermal, soc2-thermal, tj-thermal.

| Run | Precision | Swap used at start (kB) | Pages swapped out | Lowest available memory (MiB) | Highest temperature (C) |
|---|---|---|---|---|---|
| run6 | FP32 | 0 | 0 | 5464 | cpu-thermal 54.5, gpu-thermal 55.0, soc0-thermal 53.8, soc1-thermal 54.9, soc2-thermal 53.3, tj-thermal 55.0 |
| run6 | TensorRT FP32 | 0 | 0 | 5483 | cpu-thermal 54.2, gpu-thermal 54.8, soc0-thermal 53.5, soc1-thermal 54.7, soc2-thermal 53.1, tj-thermal 54.8 |
| run6 | FP16 | 0 | 0 | 5418 | cpu-thermal 54.0, gpu-thermal 54.3, soc0-thermal 53.1, soc1-thermal 54.2, soc2-thermal 52.8, tj-thermal 54.3 |
| run6 | INT8 | 0 | 0 | 5592 | cpu-thermal 53.8, gpu-thermal 54.2, soc0-thermal 53.0, soc1-thermal 54.1, soc2-thermal 52.5, tj-thermal 54.2 |
| run7 | FP32 | 0 | 0 | 5334 | cpu-thermal 54.8, gpu-thermal 55.3, soc0-thermal 54.1, soc1-thermal 55.2, soc2-thermal 53.7, tj-thermal 55.3 |
| run7 | TensorRT FP32 | 0 | 0 | 5334 | cpu-thermal 54.3, gpu-thermal 54.8, soc0-thermal 53.6, soc1-thermal 54.7, soc2-thermal 53.2, tj-thermal 54.8 |
| run7 | FP16 | 0 | 0 | 5350 | cpu-thermal 54.2, gpu-thermal 54.6, soc0-thermal 53.4, soc1-thermal 54.6, soc2-thermal 52.9, tj-thermal 54.6 |
| run7 | INT8 | 0 | 0 | 5478 | cpu-thermal 53.8, gpu-thermal 54.2, soc0-thermal 53.2, soc1-thermal 54.3, soc2-thermal 52.7, tj-thermal 54.3 |
| run8 | FP32 | 0 | 0 | 5371 | cpu-thermal 54.8, gpu-thermal 55.2, soc0-thermal 54.0, soc1-thermal 55.1, soc2-thermal 53.5, tj-thermal 55.2 |
| run8 | TensorRT FP32 | 0 | 0 | 5364 | cpu-thermal 54.3, gpu-thermal 54.9, soc0-thermal 53.7, soc1-thermal 54.8, soc2-thermal 53.3, tj-thermal 54.9 |
| run8 | FP16 | 0 | 0 | 5369 | cpu-thermal 54.1, gpu-thermal 54.6, soc0-thermal 53.4, soc1-thermal 54.6, soc2-thermal 52.9, tj-thermal 54.6 |
| run8 | INT8 | 0 | 0 | 5475 | cpu-thermal 53.9, gpu-thermal 54.5, soc0-thermal 53.3, soc1-thermal 54.5, soc2-thermal 52.8, tj-thermal 54.5 |

Each judged run's GPU jobs, from the samples taken during each job, from its start to its end:

| Run | Job | Lowest available memory (MiB) | Pages swapped out |
|---|---|---|---|
| run6 | bench_deploy_fp16 | 5527 | 0 |
| run6 | bench_deploy_fp32-trt | 5543 | 0 |
| run6 | bench_deploy_fp32 | 5515 | 0 |
| run6 | bench_deploy_int8 | 5653 | 0 |
| run6 | bench_fp16 | 5418 | 0 |
| run6 | bench_fp32-trt | 5483 | 0 |
| run6 | bench_fp32 | 5464 | 0 |
| run6 | bench_int8 | 5592 | 0 |
| run6 | build_fp16 | 4882 | 0 |
| run6 | build_fp32-trt | 4966 | 0 |
| run6 | build_int8 | 4322 | 0 |
| run6 | eval_fp16 | 4907 | 0 |
| run6 | eval_fp32-trt | 4973 | 0 |
| run6 | eval_fp32 | 4807 | 0 |
| run6 | eval_int8 | 4980 | 0 |
| run6 | export | 5708 | 0 |
| run6 | gpu_check | 5627 | 0 |
| run7 | bench_deploy_fp16 | 5475 | 0 |
| run7 | bench_deploy_fp32-trt | 5466 | 0 |
| run7 | bench_deploy_fp32 | 5398 | 0 |
| run7 | bench_deploy_int8 | 5578 | 0 |
| run7 | bench_fp16 | 5350 | 0 |
| run7 | bench_fp32-trt | 5334 | 0 |
| run7 | bench_fp32 | 5334 | 0 |
| run7 | bench_int8 | 5478 | 0 |
| run7 | build_fp16 | 4857 | 0 |
| run7 | build_fp32-trt | 5062 | 0 |
| run7 | build_int8 | 4393 | 0 |
| run7 | eval_fp16 | 4796 | 0 |
| run7 | eval_fp32-trt | 4795 | 0 |
| run7 | eval_fp32 | 4775 | 0 |
| run7 | eval_int8 | 4849 | 0 |
| run7 | export | 5712 | 0 |
| run7 | gpu_check | 5749 | 0 |
| run8 | bench_deploy_fp16 | 5468 | 0 |
| run8 | bench_deploy_fp32-trt | 5487 | 0 |
| run8 | bench_deploy_fp32 | 5409 | 0 |
| run8 | bench_deploy_int8 | 5553 | 0 |
| run8 | bench_fp16 | 5369 | 0 |
| run8 | bench_fp32-trt | 5364 | 0 |
| run8 | bench_fp32 | 5371 | 0 |
| run8 | bench_int8 | 5475 | 0 |
| run8 | build_fp16 | 4836 | 0 |
| run8 | build_fp32-trt | 4951 | 0 |
| run8 | build_int8 | 4299 | 0 |
| run8 | eval_fp16 | 4832 | 0 |
| run8 | eval_fp32-trt | 4806 | 0 |
| run8 | eval_fp32 | 4754 | 0 |
| run8 | eval_int8 | 4869 | 0 |
| run8 | export | 5594 | 0 |
| run8 | gpu_check | 5602 | 0 |

RAM was not a constraint in runs 6-8: the lowest available memory during any job was 4299 MiB, and 0 pages were swapped out.
<!-- repeats:end -->

### Provenance

A benchmark pools three timed repeats of its loop. What each cell is a median of, what every log records, how the runs were set up and what the runs that were not judged gave are in [Provenance](docs/provenance.md).

## Continuous integration

CI runs on every push to `main`, on every pull request, weekly on a schedule, so an advisory published against an unchanged pin fails the audit, and on demand; cancels a run that a newer push supersedes, and stops a job after 30 minutes. It uses only the CPU, so the GPU and TensorRT tests in `tests/test_gpu.py` skip there, and `-rs` names each skip in the log. `PDORIN_STRICT_SKIPS=1` makes any other skip fail the run. `pip-audit` checks the pinned CPU set and the board's pin file for known vulnerabilities: it strips each local version suffix first, so `torch` 2.14.1+cu130 is audited as 2.14.1, and runs with `--no-deps` on the pin files; the system TensorRT the board uses is in neither file. `tests/test_ci_contract.py` fails if `.github/workflows/ci.yml` runs anything other than this:

<!-- ci:begin -->
```sh
# CI: ubuntu-24.04, Python 3.11 and 3.12
python -m pip install --require-hashes -r requirements/ci-cpu.lock
python -m pip install --no-deps --no-build-isolation -e .
python -m venv --clear .cache/pip-audit
.cache/pip-audit/bin/python -m pip install --require-hashes -r requirements/pip-audit.lock
sed -E 's/^([A-Za-z0-9_.-]+==[^+ ;]+)[+][A-Za-z0-9.]+/\1/' requirements/ci-cpu.txt > .cache/pip-audit/ci-cpu.txt
sed -E 's/^([A-Za-z0-9_.-]+==[^+ ;]+)[+][A-Za-z0-9.]+/\1/' constraints/jetson-orin.txt > .cache/pip-audit/jetson-orin.txt
.cache/pip-audit/bin/pip-audit --strict --no-deps --disable-pip -r .cache/pip-audit/ci-cpu.txt
.cache/pip-audit/bin/pip-audit --strict --no-deps --disable-pip -r .cache/pip-audit/jetson-orin.txt
ruff check .
ruff format --check .
PDORIN_STRICT_SKIPS=1 python -m pytest -rs
python scripts/check_planted_defects.py --cpu-only
```
<!-- ci:end -->

Negative controls: `tests/planted_defects.py` registers 42 planted defects, and `python scripts/check_planted_defects.py` plants each one in a fresh clone and checks that its test fails; the release check requires all 42 to be caught, and `tests/planted_results.txt` holds the recorded lines of the GPU entries and of the CPU run, assembled by the release helper, the author's script outside this repository that assembles the file, whose header states when it ran and that it was made from the files of the commit that last changed it; a test fails once any other file has changed since, so the release check, which sets `PDORIN_RELEASE_CHECK=1`, fails on a commit that changes any other file until the planted run is redone on the board; CI and contributors' runs skip that test. The check does not prove that a run happened: it reads only the file's header and the file's git history, so an edit of the file alone passes it with no run; CI plants every CPU defect with `python scripts/check_planted_defects.py --cpu-only` and fails unless each is caught; the GPU entries' lines are the author's recorded run on the board. They cover 23 of the 41 test files, 18 more each define a named negative test, which `tests/test_negative_controls.py` checks exists in its file, and no test file has neither. `tests/test_negative_controls.py` fails if these numbers differ from the registry and the test files.

## Repository layout

`scripts/generate_tree.py --write` generates this tree from `git ls-files`, and `tests/test_readme_tree.py` fails if it differs from what the script generates.

<!-- tree:start -->
```text
peddet-orin/
├── .github/
│   ├── ISSUE_TEMPLATE/              bug report, feature request and the private security link
│   ├── workflows/
│   │   └── ci.yml                   pip-audit, ruff and the CPU tests on Python 3.11 and 3.12
│   └── PULL_REQUEST_TEMPLATE.md
├── constraints/
│   ├── jetson-orin.lock             the same pins with the sha256 of every file
│   └── jetson-orin.txt              every pin for the board venv
├── docs/                            documents beside the README
│   ├── data-and-licences.md         the data, weights and licences the benchmark uses
│   ├── hardware-and-software.md     the board and software stack the results were measured with
│   ├── judged-window-rule.md        the window rule, as amended, and its outcome; it selected no published run
│   ├── limitations.md               what the measurements do not cover
│   ├── provenance.md                what each published cell is a median of and what every log records
│   ├── quickstart.md                installing the package on the board
│   └── reproduce.md                 the conditions and commands to re-measure the results
├── manifests/
│   └── calibration_train2017.sha256  the 500 calibration images and their sha256 hashes
├── requirements/
│   ├── ci-cpu.lock                  the same pins with the sha256 of every file
│   ├── ci-cpu.txt                   the CPU-only set for CI
│   ├── pip-audit.lock               pip-audit and its dependencies, with hashes
│   └── pip-audit.txt                the pip-audit release CI audits with
├── runs-attempts/                   the attempts and complete runs that were not judged, most with where they stopped
├── runs-repeat/                     the judged runs the results table is built from, with their QUIET lines and samples
├── runs-superseded/                 complete runs, not judged, replaced by those under runs-repeat/ and kept with their files
├── runs-unquieted/                  one unquieted pass of this release's code on the board; not judged, in no table
├── runs/                            the earlier run's JSON logs, one per measurement, shown apart from the judged runs
├── scripts/
│   ├── host/                        generic QUIET gate, sampler and root setup, written after the judged runs; not the scripts that ran them
│   │   ├── host_setup.py            quiets a host for a window as root, and starts its units again, from a units file
│   │   └── quiet.py                 the QUIET gate and the host sampler
│   ├── check_planted_defects.py     plants each registered defect and checks that its test fails
│   ├── ci_local.sh                  runs the CI matrix locally, one venv per Python version
│   ├── compare_logs.py              checks a re-measure against the judged median within the PRD tolerances
│   ├── fetch_coco.py                fetches COCO 2017 over HTTPS from COCO's S3 bucket, path-style, into data/
│   ├── generate_table.py            writes the README's generated blocks from runs/, runs-repeat/, runs-superseded/ and runs-attempts/
│   ├── generate_tree.py             writes this tree from git ls-files
│   ├── gpu_bounds.py                measures on the board what the GPU tests' bounds are set from
│   ├── lock_hashes.py               writes a hashed .lock beside a pin file
│   ├── recompute_ap.py              recomputes an eval log's AP from its detections file; logs written from the 0.1.1 release commit on, the judged logs and those in runs-unquieted/ carry none
│   └── recompute_stats.py           recomputes a benchmark log's figures from its raw side file; logs written from the 0.1.1 release commit on, the judged logs carry none, those in runs-unquieted/ do
├── src/
│   └── peddet_orin/                 export, engine builds, evaluation, benchmarks and run logs
├── tests/                           CPU tests, GPU and TensorRT tests, and the repository-rule tests
├── .editorconfig
├── .gitignore
├── AGENTS.md                        rules for changes, with the commit-message rule
├── CHANGELOG.md
├── CITATION.cff
├── CODE_OF_CONDUCT.md
├── CONTRIBUTING.md
├── LICENSE
├── NOTICE
├── PRD.md                           requirements, their acceptance checks and the tests that cover them
├── pyproject.toml
├── QUEUE.md                         open and not-shipped work
├── README.md
└── SECURITY.md
```
<!-- tree:end -->

## How to cite

If you use this software or its results, please cite it. `CITATION.cff` holds the metadata, and GitHub shows it as "Cite this repository". In BibTeX:

```bibtex
@software{hassan_peddet_orin_2026,
  author  = {Hassan, Ahmed},
  title   = {peddet-orin: person detection on a Jetson Orin Nano Super in FP32, FP16 and INT8},
  version = {0.1.2},
  year    = {2026},
  url     = {https://github.com/ahmedhassan-eng/peddet-orin}
}
```

## Authorship

Built by AI coding agents under my direction ([Ahmed Hassan](https://github.com/ahmedhassan-eng)); I set the acceptance bar and made the release decisions.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md), the [code of conduct](CODE_OF_CONDUCT.md) and, for vulnerabilities, [SECURITY.md](SECURITY.md).

## Licence

The package's licence is `Apache-2.0 AND BSD-3-Clause`. One file is BSD-3-Clause as well as Apache-2.0: `src/peddet_orin/postprocess.py`, which follows torchvision's SSD postprocess; torchvision's copyright notice and BSD 3-Clause licence are in [NOTICE](NOTICE). Every other file is Apache-2.0 ([LICENSE](LICENSE)); `CITATION.cff` gives `Apache-2.0`, because CFF reads a list of licences as a choice between them. The data's terms, and where to check the pretrained weights' terms, are in [Data, weights and licences](docs/data-and-licences.md).
