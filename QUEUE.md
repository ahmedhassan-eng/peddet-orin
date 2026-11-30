# Queue

| Item | Status |
|---|---|
| A new judged window at one frozen commit, under the rule in `docs/judged-window-rule.md` | a window under this rule ran on 2026-11-22 and gave no complete run (`docs/judged-window-rule.md`, Outcome); none runs before 0.1.2's tag |
| Re-measure so that each published benchmark log has its raw timings and power side file; the code that writes it ships, and the published logs, which predate it, lack it | not planned: it needs a measurement window, and none runs before 0.1.2's tag |
| Re-measure so that each published log records the sha256 of its inputs (annotations, image names, ONNX file); the code that records them ships, and the published logs, which predate it, lack them | not planned: it needs a measurement window, and none runs before 0.1.2's tag |
| Publish each eval's raw detections file as a release asset, so AP can be recomputed from the published runs with scripts/recompute_ap.py | not planned: it needs a measurement window, and none runs before 0.1.2's tag |
| Re-measure so that each published benchmark log records its image pool count; the code that records it ships, and the published logs, which predate it, lack it | not planned: it needs a measurement window, and none runs before 0.1.2's tag |
| Re-measure so that each published log records why an unread GPU-process count was not read; the code that records it ships, and the published logs, which predate it, lack it | not planned: it needs a measurement window, and none runs before 0.1.2's tag |
| Move the README's 8 generated blocks (summary, stages, results, deploy, int8, repeats, ci and tree) to docs/, with their tests | planned after 0.1.2 |
| A PyTorch wheel built for the GPU's compute capability 8.7; the published PyTorch rows ran on a wheel that warns it does not support this GPU | not planned: it needs a measurement window, and none runs before 0.1.2's tag |
| Show TF32 is off by a check that can fail: on this board the seeded network's error is no larger with TF32 on (1.13e-5 against 1.35e-5), so a tolerance cannot tell them apart | planned after 0.1.2 |
| Locked-clock benchmark with `jetson_clocks`; this repository sets no clock lock. In the judged runs the GPU governor read `performance` with the GPU clock at its maximum in every sample, and the CPU clocks ran under `schedutil` | planned for 0.2.0 |
| Move the `tegrastats` reader out of the timed process, as the clock reader already is | planned for 0.2.0 |
| One shared image decode for the benchmark's timed loop and `preprocess.load_rgb`, which today hold two copies of the same decode | planned after 0.1.2 |
| A guard in the test suite that refuses the GPU tests unless the run holds the board's GPU lock; today none exists | planned after 0.1.2 |
| Benchmark the precisions in an order randomised per run, so a drift within a run does not fall on the later precisions; today every run uses one fixed order | planned for 0.2.0 |
| Hold a GPU lock in the run script and record it in each log, and count the other GPU processes on this board; today the NVML query raises here, the count is recorded as `UNREADABLE`, and `pynvml` is not in the pinned locks | planned after 0.1.2 |
| Check the extracted COCO files against a manifest; today the archives are checked by MD5 and sha256 and the files after extraction are trusted | planned after 0.1.2 |
| Refuse to run a source checkout on a Python outside 3.11 and 3.12 at run time; today only `requires-python` limits installs | planned after 0.1.2 |
| Write each run log atomically, by a rename, so a stopped job leaves no partial log | planned after 0.1.2 |
| Harden the measured code's error paths found in a pre-release review: a tegrastats child left running when its reader thread fails to start; a corrupt pool JPEG raised as a traceback; non-finite detection boxes written into the detections file; an ONNX check that accepts a missing batch dimension; CUDA failures reported as engine-load failures; a full disk leaving a partial log; two runs in one second sharing a log name; oversized integers and list-typed kind or precision raising in the log check; a raw file name without its sha256 | planned for 0.2.0 |
| Count only clock readings taken during timing, and compare each sample with the maximum read with it; hash the pool images from the list the benchmark loaded, not a second directory scan; read each model file once and hash those bytes; redact path arguments in a logged command before they are joined | planned for 0.2.0 |
| Say that FP16 is allowed, not guaranteed, for a layer TensorRT does not run in INT8, in `engine_build.py`, `runlog.py` and the CHANGELOG | planned for 0.2.0 |
| In `scripts/compare_logs.py`, judge a re-measure without a build log as OUT even when the reference has no build log or records no builder flags; today that case gives no OUT line, and the published reference has both | planned for 0.2.0 |
| Tests found weak in a pre-release review: wait for clock samples instead of a fixed sleep; record `_write` in the no-power test; key the judged pins by path, not by file name; refuse an undated CHANGELOG heading; reject non-finite cosine similarities in the GPU tests; compare the release freshness check against the working tree | planned for 0.2.0 |
| In the tracked-file scans of `tests/test_internal_ids.py`, read a file that is not UTF-8 instead of skipping it whole | planned for 0.2.0 |
| In the record hash check, refuse a hex run of 65 or more digits as well as a 64-digit sha256 that names no shipped file; today a raw sha256 with one extra digit passes | planned for 0.2.0 |
| In the record hash check, read record files whatever the case of their name; today only `RECORD.txt` is checked | planned for 0.2.0 |
| Record the console script's name as a run log's `command` program when the run starts from a `peddet-orin-*` script; today it reads `python` | planned for 0.2.0 |
| Check that `tegrastats` is present with the benchmark's other up-front checks, before warm-up and timing; today a missing one is found after the timed loop | planned for 0.2.0 |
| Record in each run log the path the package ran from (`peddet_orin.__file__`) and whether it is the checkout's own `src/`, so a log made with `PDORIN_ROOT` or an installed copy says so | planned for 0.2.0 |
| In the run log check, refuse `avg_power_w` `UNREADABLE` beside `power_samples` above 0, and raise `schema_version` with the next change to the log's fields | planned for 0.2.0 |
| Run one benchmark with the CPU clocks locked, to bound how much the unlocked governor moves the end-to-end figures | not in 0.1.2: it needs a measurement window |
| Rename the PyTorch row (a generic wheel that warns it does not support this GPU), the INT8 row (FP16 and TF32 fallback allowed) and the postprocess-share header, whose labels the tests pin | planned for 0.2.0 |
| Publish clean copies of the as-run sampler `sysmon.sh`, run script `run-repeat.sh` and GPU-job wrapper `gpu-job.sh`, with their host-specific names and notes removed, each beside the as-run sha256 the README names | planned for 0.2.0 |
| Commit runs 1 and 2's logs of 2026-11-14 at `025171d`, kept on the host | done in 0.1.2, under `runs-attempts/` |
| Log the INT8 engine's per-layer precision, each INT8 build's calibration-cache sha256 and each benchmark's per-frame candidate counts | not planned: it needs a measurement window, and none runs before 0.1.2's tag |
| Refuse negative power in the log check; zero or negative latencies and FPS, unordered percentiles and negative counts are refused already | planned after 0.1.2 |
| Compare the judged runs' environments before taking the median | planned after 0.1.2 |
| Refuse `http` and credential-carrying URLs in `scripts/lock_hashes.py` | planned after 0.1.2 |
| Check the model's class count against COCO's 91 when the weights load | planned after 0.1.2 |
| Judge 5 or more quieted runs per release; this release judges 3 | planned for 0.2.0 |
| Report all-class COCO mAP beside person AP, as an anchor against torchvision's published figure for these weights, in the same evaluation job as the precision and recall row | needs a GPU evaluation run, planned for 0.1.3 |
| Give the end-to-end energy per frame a range across runs | planned after 0.1.2 |
| Tie the planted-results freshness check to a recorded planted run, not to the commit that last touched `tests/planted_results.txt`; today a one-character edit to that file satisfies it, and the release check fails on every commit that does not touch it | planned after 0.1.2 |
| Scan only this repository's own commits for trailers, so one merged commit with a sign-off or co-author trailer line does not fail the release check, and check the 72-character subject rule, which commit 148cc11 breaks with 77 | planned after 0.1.2 |
| Write a re-measure into its own directory, not `runs/`, which the repeat block reads by its newest clean logs; `scripts/compare_logs.py` now tells a re-measure in `runs/` from the committed logs by git, but a re-measure in `runs/` still makes `tests/test_readme_table.py` fail in the reproducer's checkout | planned after 0.1.2 |
| Mark in `src/peddet_orin/postprocess.py` the steps that follow torchvision's SSD postprocess; `NOTICE` holds torchvision's copyright notice and BSD-3-Clause text | planned after 0.1.2 |
| Give `requirements/pip-audit.lock` a header naming the tool and command that made it; today it has `# via` comments only | planned after 0.1.2 |
| Return to COCO's own host name for downloads if it serves a certificate that covers it; today `scripts/fetch_coco.py` uses the path-style S3 address, which AWS calls legacy, and the MD5 and sha256 checks pin the data whichever host serves it | planned after 0.1.2 |
| Measure the effect of the 3 s idle between warm-up and timing (`BASELINE_SAMPLE_S` in `src/peddet_orin/benchmark.py`) on the first timed iterations; today it is not measured | not planned: it needs a measurement window, and none runs before 0.1.2's tag |
| Tag `8427133`, the judged runs' commit; today it is named only by its sha | planned after 0.1.2 |
| Read `__version__` from the checkout's `pyproject.toml` before an installed distribution's metadata when running from a source checkout; today an installed version wins | planned after 0.1.2 |
| Read the peak process RSS after the run log has loaded ONNX Runtime, or keep stating that the RSS excludes it | done in 0.1.1 |
| Let R-11 fail on a real outlier: judge a held-out run against the others' median, or report the spread beside the tolerances | the spread is reported (done in 0.1.1); failing on an outlier is the row for 0.2.0 below |
| Explain the INT8 person AP difference between builds, 26.74 at `025171d` against 26.83 at `17a1ee2` and `8427133`, or give it as a range; report INT8 AP as a cross-build range | planned after 0.1.2 |
| Put the responsible-use note under the summary, not last in Limitations; expand the name "peddet" where it first appears | planned after 0.1.2 |
| Move the judged runs to `runs/` and keep the earlier and superseded runs apart, so the shipped logs lead with the judged set | planned after 0.1.2 |
| Add a cooldown between benchmarks, so a thermal drift within a run does not fall on the later precisions | planned after 0.1.2 |
| Summarise the sampler files or ship them as release assets; today they are most of the tree's size | planned after 0.1.2 |
| Plant defects in the device copies and the timed-region boundaries, each with a test that catches it; today the TensorRT path has 3 planted defects (the stream synchronize, the FP32 build's flags and the INT8 calibration input) | planned after 0.1.2 |
| Report how much of the INT8 engine runs in INT8, from a per-layer precision summary of one build (IEngineInspector) with a trtexec cross-check; today no log shows it | not planned: it needs a measurement window, and none runs before 0.1.2's tag |
| Say that the stage logs put the whole INT8-FP16 end-to-end gap in the postprocess stage, and that INT8 always ran after FP16, so no log separates the detection count from run order | planned after 0.1.2 |
| Log the benchmark's idle-baseline power, which its baseline tegrastats lines hold, and report energy above idle | not planned: it needs a measurement window, and none runs before 0.1.2's tag |
| Decide whether to redact the GCID that every log's `nv_tegra_release` string carries | planned after 0.1.2 |
| State in SECURITY.md that the network guard refuses internet connections from the test process only, not from a subprocess a test starts | done in 0.1.1 |
| Name the base of the INT8-FP16 engine gap in the README's tolerance sentence (5.5% of INT8's p50, 5.2% of FP16's) | planned after 0.1.2 |
| Re-add a train2017 archive subcommand to `scripts/fetch_coco.py`, with its sha256 pinned from a verified fetch, if a full train2017 fetch is ever needed; it was dropped because nothing here reads it | planned for 0.2.0 |
| Load the pretrained weights from the bytes whose sha256 was checked, not by name after the check, in `src/peddet_orin/model.py` | planned after 0.1.2 |
| Generate the repeat block's RAM sentence with the swap evidence it rests on, and move the fixed prose inside the generated markers into the generator's tests | planned after 0.1.2 |
| Test the clock sampler against a real devfreq file, not only fake clock files | planned after 0.1.2 |
| Check a convolution, not only a matmul and NMS, in `python -m peddet_orin.gpu_check` | planned after 0.1.2 |
| Split the INT8 comparison's joined sentence in the generated INT8 block into one sentence per tolerance | planned after 0.1.2 |
| Widen the run log's absolute-path pattern so a path that follows a word character, `.`, `-` or `~` is replaced too | planned after 0.1.2 |
| Precision, recall, F1 and AP by object size for the person class at the deploy-style score threshold of 0.5 | needs a GPU evaluation run on the board, planned first in 0.1.3 |
| Latency while other work loads the CPU or GPU; every judged run was measured on a quieted board | not in 0.1.2: it needs a measurement window with a stated load |
| Sustained and thermal runs: latency, clocks and temperature over a long run, not three short benchmarks | not in 0.1.2: it needs a long measurement window with the cooling recorded |
| Benchmarks in power modes other than `MAXN_SUPER` | not in 0.1.2: it needs a measurement window per power mode |
| Worst-case latency: the slowest frame, past the p99 the logs keep | not in 0.1.2: it needs the run log to record the maximum, and a measurement window |
| Run the TensorRT benchmarks in a process that does not load PyTorch, and measure their peak RSS there | not in 0.1.2: it needs a code change and a measurement window |
| A library API, so other code can call the detector and not only run the modules from a checkout | not in 0.1.2: it needs an API and its tests |
| A camera input path, timing frames from a camera instead of JPEG images decoded from memory | not in 0.1.2: it needs a camera on the board and a measurement window |
| A ROS 2 node | not in 0.1.2: it needs ROS 2 on the board and its own tests |
| Engine load time: how long a built TensorRT engine takes to deserialize before its first frame | not in 0.1.2: it needs a code change to time it and a measurement window |
| Idle board power, with nothing running, as a baseline for the power column | not in 0.1.2: it needs a measurement window |
| JetPack 6 support, measured on a JetPack 6 image | not in 0.1.2: it needs a JetPack 6 board image and a measurement window |
| Board identity in the judged logs: they were written before the run log recorded `board_model`, so they do not name the module | not in 0.1.2: it needs a measurement window, whose logs record it |
| Round-trip precision of the raw side file: write the raw times at a precision that lets `scripts/recompute_stats.py` recompute every FPS within its tolerance at any frame rate | planned after 0.1.2 |
| Write the sampler's swap counters as changes over each job, not as counts since the board's boot | planned after 0.1.2 |
| Name the host sampler and the GPU clock reader in the README's list of processes beside the timed loop | planned after 0.1.2 |
| Make `scripts/compare_logs.py` print NOT COMPARABLE when a re-measure has no QUIET record beside its logs | planned after 0.1.2 |
| Record `PDORIN_DEBUG` in each run log, so a log made with debug output on says so | planned after 0.1.2 |
| Record the TF32 flags of the PyTorch backend in the eval and benchmark logs | planned after 0.1.2 |
| Record which CPU cores each cpufreq policy governs, so the clock notes can name the cores the timed process ran on | planned after 0.1.2 |
| Give the min-max of every complete run beside the judged runs' (n=9: runs 1-5, the 2026-11-17 run 6 and runs 6-8), as a separate note, not a new table | planned after 0.1.2 |
| Extend the same-code pin (`REACHED_NAMES` in `tests/test_benchmark_measurement.py`) to `_summary`, the power, RAM and RSS functions, the pool pick, the samplers, the statistics functions, `runlog.py` and `engine_build.py`, so "unchanged since `8427133`" is test-backed for each | planned after 0.1.2 |
| List the deploy-style benchmark gates (`bench_deploy_<precision>`) in `required_gates` in `scripts/generate_table.py` | planned after 0.1.2 |
| In `job_memory` in `scripts/generate_table.py`, give no swap-out delta, not 0, for a job with fewer than two sampler lines | planned after 0.1.2 |
| Harden the generators: name the `run*` directories the repeat block does not read, sort run directories by number, refuse a log missing a needed key with one line instead of a KeyError, catch more than `TableError` in `scripts/compare_logs.py`, and take the notes' typed constants (`sbin`, the 0.2.0 run count, "superseded runs 3-5") from data | planned after 0.1.2 |
| In `docs/reproduce.md`, check out the release tag after the clone and show `--output` in the re-measure commands | planned after 0.1.2 |
| Test the hand-typed figures outside the generated markers (README's notes and Quickstart, `docs/limitations.md`) against the logs | planned after 0.1.2 |
| Say in the generated blocks how they round: MiB is kB // 1024, and every deviation is from the unrounded values | planned after 0.1.2 |
| A glossary in `docs/provenance.md`, by the author's record, of the attempt records' fields and particulars: `HELPERS-DONE`, `INVARIANT-CPU`, `perf-maps`, `PARKED`, `would-be`, `fail=`, the gate line's counters, `inferred_slice`, run1's FP16 load before timing, and the `quiet.txt` format change between run1 and run2 | planned after 0.1.2 |
| Decide whether the README names the unpublished as-run scripts by full sha256 or by 8-digit prefixes (the sampler's full pin stays: the generator reads it), and whether the test patterns spell out private id formats | planned after 0.1.2 |
| Say in the next CHANGELOG entry that the deleted `ac10495` set's logs can be read in the public history at `7664f72`'s `runs/` | planned after 0.1.2 |
| Let R-11 fail on a real outlier with 3 runs: judge each run against the others' median, and set the INT8 AP tolerance from the 0.09 build-to-build shift, not 0.50; the "done in 0.1.1" row's check still compares the runs with their own median | planned for 0.2.0 |
| Say directly above the summary table that its end-to-end columns are mostly CPU postprocess and that the decode and preprocess times differ between job kinds, so an end-to-end difference there is not attributable to precision alone (the table is generated: a generator change) | planned after 0.1.2 |
| Say the number of quieted runs in the repeat block's R-11 line from the runs read (`len(runs)`), not the fixed word "three" in `scripts/generate_table.py`, so a fourth quieted run does not make it false | planned after 0.1.2 |
| A test that recomputes the sha256 of the Rule section of `docs/judged-window-rule.md` and compares it with the value the document gives | planned after 0.1.2 |
| Check numpy, Pillow and pycocotools too in `tests/test_pins_match_logs.py` (`LOGGED`) | planned after 0.1.2 |
| In `tests/strict_skips.py`, accept the release skip reason only from the tests that give it, and a GPU skip only with a GPU reason | planned after 0.1.2 |
| Pin the 0.1.1 CHANGELOG section's sha256 in `tests/test_changelog.py`, as the 0.1.0 section is | planned after 0.1.2 |
| In `scripts/host/quiet.py`, make the SIGTERM handler set a flag and write the last sample from the loop, not into the stream it interrupts | planned after 0.1.2 |
| One label per run in prose and records: "run 6 of 2026-11-17" (`runs-attempts/run6-window1/`) against judged run6, and a line in each `RECORD.txt` mapping the run script's labels (`w2a1-`, `would-be=run9`) to directories | planned after 0.1.2 |
| Say under "How the judged runs were chosen" that `run6-window1`'s `src/` equals `8427133`'s and that it ran 10 of the 17 jobs | planned after 0.1.2 |
| Add to the stages note that the TensorRT engine p50 is also 0.9-2.1% slower in the main benchmark than in the deploy-style one | planned after 0.1.2 |
| One redaction token map for the `window2/` and `trial-20261125/` records (today two spellings of the lock token), and one plain sentence that the board is the author's shared development host | planned after 0.1.2 |
| Say in `docs/limitations.md` when the idle memory fell (between each run's start gate and its first benchmark gate, after its build and eval jobs; across run7's engine builds), and that the INT8 benchmarks' peak RSS is about 91 to 115 MiB under the other precisions', main and deploy-style alike, cause not known | planned after 0.1.2 |
| Give in `docs/reproduce.md` the command that sets the GPU devfreq governor to `performance`, and say the stock value was not recorded | planned after 0.1.2 |
| In the INT8 note's cite of `run3-attempt2`, say it was an aborted attempt with swap in use | planned after 0.1.2 |
| Say in `docs/quickstart.md` what `PDORIN_DEBUG=1` profiles (the engine build and the GPU check; nothing in the timed loop), and in Provenance what wrote the trial's `perf-maps` | planned after 0.1.2 |
| Say beside the TensorRT FP32 and deploy-style results that no run but the 3 judged runs measured them | planned after 0.1.2 |
| Find why the unquieted pass's peak RSS is 2.8% to 14.9% above the judged runs' (raw-sample buffering, input hashing, host swap), and measure it on a quieted host | planned after 0.1.2 |
| In `scripts/host/host_setup.py`, check every directory above the units file, call `systemctl`, `swapoff` and `swapon` by absolute path with a time bound, and record the units and swap state at `stop` so `start` restores only those, also when `swapoff` runs over its bound or the memory read fails, so no unit is left stopped, and let `start` run without a memory read | planned after 0.1.2 |
| Check each run log's `iterations` keys per kind, and require 1000 timed, 50 warm-up and 3 or more repeats for the logs that feed the table | planned after 0.1.2 |
| Choose one policy for the sums of unshipped files across README and the records (full sums or prefixes), as the RECORD rule does | planned after 0.1.2 |
| In `docs/quickstart.md`, check out the release tag, write a re-measure to its own directory, show one expected output line, pin the `apt` line, and say which system site-packages the measured code imports | planned after 0.1.2 |
| Break up the README's first screen and long paragraphs, place the responsible-use note under the summary, and name the heading that mentions a robot | planned after 0.1.2 |
| State the pretrained weights' licence terms, or say that none is published | planned after 0.1.2 |
| Write the sampler's timestamps below one second, and add a job name and the sampler's sha256 to its header | planned after 0.1.2 |
| Say in Provenance which unquieted-pass jobs ran disturbed (per-repeat p50s, `policy4` at maximum), since the load reading did not track it | planned after 0.1.2 |
| Re-warm after the 3 s idle sample before timing, or say that the first timed iterations and power samples include the ramp back up | planned after 0.1.2 |
| Derive a run log's file-name stamp and `end_utc` from one clock reading | planned after 0.1.2 |
| Write the raw side file with its precision, log name, schema version, image index per iteration and power timestamps | planned after 0.1.2 |
| Say beside the TensorRT FP32 and FP16 ordering that run6's TensorRT FP32 timing began at a load of 1.51 | planned after 0.1.2 |
| Write the power mode as `nvpmodel` prints it, newline included, or say the README joins its lines | planned after 0.1.2 |
| In `src/peddet_orin/benchmark.py`, skip the clock sampler's synchronous read (`read_once`) at `stop` when its child was left running (`stuck`), so a sysfs read that blocks cannot hang the benchmark; no record shows such a read | planned after 0.1.2 |
| Before a sampler starts, check that no earlier sampler child that outlived its kill (`end_sampler` in `src/peddet_orin/benchmark.py`) is still running | planned after 0.1.2 |
| Select the judged runs by name in `judged_stage_logs` in `tests/judged_logs.py`; today the directories it reads are exactly judged runs 6-8 | planned after 0.1.2 |
| In `scripts/host/host_setup.py`, refuse a non-finite or non-positive `--swapoff-timeout-s` before any unit is stopped | planned after 0.1.2 |
