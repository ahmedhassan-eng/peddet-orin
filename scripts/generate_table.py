# SPDX-License-Identifier: Apache-2.0
"""Generate the README's summary, stages, results, deployment-style, INT8 and repeat-run blocks from the committed logs.

Each block sits between two HTML comment markers in the README, and ``--write`` replaces them; without it every
block is printed between its markers. A test calls ``readme_matches`` so that the README cannot drift from the logs.
With judged runs under ``runs-repeat/``, each cell is the median over them; the earlier run in ``runs/`` is shown
apart and not judged. Without them, the newest clean log of each kind and precision in ``runs/`` supplies the
cells. A log made from a dirty tree is skipped, with a line on stderr. The logs that feed the table must come from
one commit, and each row's evaluation and benchmark must name the same runtime; otherwise the script exits non-zero.
TensorRT FP32 has a row only where its logs are present: the committed judged runs carry it, and a judged set
that carries it in some runs and not others stops the script. The deployment-style benchmark's logs feed only
their own block, under the same all-or-none rule, and never the results table or R-11. The results block's INT8
note also reads the INT8 eval logs under ``runs-superseded/`` and ``runs-attempts/``.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import re
import statistics
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = REPO_ROOT / "runs"
# Further full runs, one directory of logs per run: the judged ones feed the table's medians and the R-11 check.
REPEATS_DIR = REPO_ROOT / "runs-repeat"
SUPERSEDED_DIR = REPO_ROOT / "runs-superseded"
ATTEMPTS_DIR = REPO_ROOT / "runs-attempts"
# The sha256 of the host's sampler script, as every judged sampler file records it in its first line.
SYSMON_SHA256 = "aa30652bf11859de67420a4e6b64f53cc9348254f03b8a5dea424b94ed2a93ce"
# The shipped sampler, scripts/host/quiet.py, pinned by its sha256 at this commit; a test ties the pin to the file, so
# a change to quiet.py fails the suite until the pin is set again.
SHIPPED_SAMPLER_SHA256 = "08fbf8865cb90ced08c68657e228eb1eec67dd7da1baafe00b5ec626a5965782"
# The samplers whose records the generator reads: the one the 0.1.1 judged runs used, and the shipped one.
SAMPLER_SHA256S = frozenset({SYSMON_SHA256, SHIPPED_SAMPLER_SHA256})
README = REPO_ROOT / "README.md"
BEGIN_MARKER = "<!-- results:begin -->"
END_MARKER = "<!-- results:end -->"
INT8_MARKERS = ("<!-- int8:begin -->", "<!-- int8:end -->")
REPEAT_MARKERS = ("<!-- repeats:begin -->", "<!-- repeats:end -->")
DEPLOY_MARKERS = ("<!-- deploy:begin -->", "<!-- deploy:end -->")
SUMMARY_MARKERS = ("<!-- summary:begin -->", "<!-- summary:end -->")
STAGES_MARKERS = ("<!-- stages:begin -->", "<!-- stages:end -->")
# The timed iteration's stages in the order they run, as each benchmark log records them under ``results.stages``.
STAGES = ("decode", "preprocess", "engine", "postprocess")
STAGES_HEADER = (
    "| Device and precision | Decode p50 (ms) | Preprocess p50 (ms) | Engine p50 (ms) | Postprocess p50 (ms) | "
    "End-to-end p50 (ms) |"
)
STAGES_PENDING = "The per-stage times are not shown: these logs do not record the stages of both benchmark kinds."
# The deployment-style benchmark's log kind, which never feeds the results table or R-11.
DEPLOY = "benchmark_deploy"
DEPLOY_PENDING = (
    "The deployment-style benchmark (`--postprocess deploy`) is not yet measured: these logs have none of it."
)
DEPLOY_HEADER = (
    "| Device and precision | End-to-end p50/p90/p99 (ms) | End-to-end FPS | Avg power VDD_IN (W) | "
    "End-to-end energy per frame (J) | Postprocess p50 (ms) | Main benchmark postprocess p50 (ms) |"
)
# The precisions every judged run carries: PyTorch FP32, the PyTorch baseline, and TensorRT FP16 and INT8.
PRECISIONS = ("fp32", "fp16", "int8")
# TensorRT FP32, the precision baseline. The table shows its row when the judged runs carry it, as the committed
# judged runs do.
TENSORRT_FP32 = "fp32-trt"
# Every precision the table can show, in row order.
TABLE_PRECISIONS = ("fp32", TENSORRT_FP32, "fp16", "int8")
# PRD.md R-12: a benchmark log that feeds the README times at least this many repeats of its loop.
MIN_REPEATS = 3
PRECISION_NAMES = {"fp32": "FP32", TENSORRT_FP32: "TensorRT FP32", "fp16": "FP16", "int8": "INT8"}
# The precision a row's first cell names after its device and framework, and what the row is a baseline for.
ROW_PRECISION = {TENSORRT_FP32: "FP32"}
# The deploy range lines stand beside "TensorRT FP32", so the PyTorch one names its runtime, as its summary row does.
DEPLOY_RANGE_NAMES = {"fp32": "PyTorch FP32"}
BASELINES = {"fp32": " (PyTorch baseline)", TENSORRT_FP32: " (precision baseline)"}
TENSORRT_FP32_PENDING = (
    "TensorRT FP32, the precision baseline, is not yet measured: these logs have none of it, so its row is not shown."
)
INT8_DROP_LIMIT_POINTS = 2.0
POINTS = 100.0
HZ_PER_MHZ = 1_000_000
KHZ_PER_MHZ = 1_000
MISSING = "n/a"
UNREADABLE = "UNREADABLE"
# Each row's first cell names its device and its precision, e.g. "GPU, PyTorch FP32".
# The key is the ``runtime`` field the benchmark and evaluation logs record.
DEVICE_AND_FRAMEWORK = {
    "pytorch-cuda": "GPU, PyTorch",
    "pytorch-cpu": "CPU, PyTorch",
    "tensorrt-gpu": "GPU, TensorRT",
}
# Power is sampled over the whole timed loop, which runs at the end-to-end rate, so power and energy per frame sit
# with the end-to-end columns and engine FPS stays with the engine latency. Its label says it is derived from the
# engine latency alone, a bound the board never ran at, as every frame also takes the CPU steps.
HEADER = (
    "| Device and precision | Engine p50/p90/p99 (ms) | Engine-only bound FPS (1 / engine mean latency) | "
    "End-to-end p50/p90/p99 (ms) | "
    "End-to-end FPS | Avg power VDD_IN (W) | End-to-end energy per frame (J) | Peak process RSS (MiB) | "
    "Person AP@[.5:.95] | Person AP50 | INT8 path |"
)
ENERGY = "end_to_end_energy_per_frame_j"


class TableError(ValueError):
    """The logs cannot make one consistent table; the message is one line."""


def load_logs(runs_dir: Path) -> list[dict]:
    """Read every run log in the directory."""
    return [json.loads(path.read_text()) for path in sorted(runs_dir.glob("*.json"))]


def latest(logs: list[dict], kind: str, precision: str) -> dict | None:
    """Return the newest clean log of a kind and precision, or ``None``; say on stderr which dirty ones it skips."""
    matching = [log for log in logs if log["kind"] == kind and log["precision"] == precision]
    for log in matching:
        if log.get("dirty") is not False:
            print(f"skipping dirty log: {kind} {precision} ending {log.get('end_utc')}", file=sys.stderr)
    clean = [log for log in matching if log.get("dirty") is False]
    return max(clean, key=lambda log: log["end_utc"]) if clean else None


# The logs that feed the block, by kind and precision; a judged repeat run must carry every one.
WANTED = (
    *[(kind, precision) for precision in PRECISIONS for kind in ("benchmark", "eval")],
    ("build", "fp16"),
    ("build", "int8"),
    ("gpu_check", "fp32"),
)
# Groups of logs later code added; the committed judged runs carry both. Each group is absent from every judged run
# or complete in every one; anything between stops the script, so a row or block never mixes runs that measured it
# with runs that did not.
OPTIONAL_GROUPS: dict[str, tuple[tuple[str, str], ...]] = {
    "TensorRT FP32": (("benchmark", TENSORRT_FP32), ("eval", TENSORRT_FP32), ("build", TENSORRT_FP32)),
    "deployment-style benchmark": tuple((DEPLOY, precision) for precision in TABLE_PRECISIONS),
}


def measured(chosen: dict) -> list[str]:
    """The precisions with a row: the three every run carries, and TensorRT FP32 when any of its logs is present."""
    return [
        precision
        for precision in TABLE_PRECISIONS
        if precision in PRECISIONS or any(key in chosen for key in OPTIONAL_GROUPS["TensorRT FP32"])
    ]


def check_groups(runs: list[tuple[str, dict]], judged: bool = True) -> None:
    """Stop with ``TableError`` unless each optional group is absent from every run or complete in each. ``judged``
    names each run as a judged run; otherwise it is a directory of logs read by its newest logs, as ``runs/`` is."""
    for group, keys in OPTIONAL_GROUPS.items():
        complete = []
        for name, chosen in runs:
            have = [key in chosen for key in keys]
            if any(have) and not all(have):
                absent = [f"{kind} {precision}" for kind, precision in keys if (kind, precision) not in chosen]
                missing = ", ".join(absent)
                where = f"judged run {name}" if judged else f"{name}/"
                raise TableError(f"{where} has some {group} logs but no clean log for {missing}")
            complete.append(all(have))
        if any(complete) and not all(complete):
            raise TableError(f"{group} logs are in {sum(complete)} of the {len(runs)} judged runs, not all or none")


def energy_per_frame_j(results: dict) -> float | str:
    """Joules per frame at the end-to-end rate: the mean power over the timed loop divided by its frame rate."""
    power, fps = results.get("avg_power_w"), results.get("end_to_end", {}).get("fps")
    if _is_plain_number(power) and _is_plain_number(fps) and fps > 0:
        return power / fps
    return power if isinstance(power, str) else MISSING


def _with_energy(log: dict) -> dict:
    """A benchmark log with its energy per frame added to a copy of its results; other logs unchanged."""
    if log["kind"] not in ("benchmark", DEPLOY):
        return log
    log = copy.deepcopy(log)
    log["results"][ENERGY] = energy_per_frame_j(log["results"])
    return log


def select(logs: list[dict]) -> dict[tuple[str, str], dict]:
    """Pick the logs that feed the block, keyed by kind and precision, and check they agree. Each benchmark log
    gains its energy per frame, so a median over runs takes the median of each run's figure."""
    wanted = (*WANTED, *(key for keys in OPTIONAL_GROUPS.values() for key in keys))
    chosen = {key: _with_energy(log) for key in wanted if (log := latest(logs, *key)) is not None}
    commits = sorted({log["commit"] for log in chosen.values()})
    if len(commits) > 1:
        raise TableError(f"the logs feeding the table come from {len(commits)} commits: {', '.join(commits)}")
    for precision in TABLE_PRECISIONS:
        benchmark, evaluation = chosen.get(("benchmark", precision)), chosen.get(("eval", precision))
        if benchmark and evaluation and benchmark["results"]["runtime"] != evaluation["results"]["runtime"]:
            raise TableError(
                f"{PRECISION_NAMES[precision]} eval runtime {evaluation['results']['runtime']} differs from "
                f"benchmark runtime {benchmark['results']['runtime']}"
            )
    for (kind, precision), log in chosen.items():
        repeats = log["results"].get("repeats") if kind in ("benchmark", DEPLOY) else None
        if repeats is not None and repeats < MIN_REPEATS:
            raise TableError(
                f"{PRECISION_NAMES[precision]} {kind} log times {repeats} repeats; a published one times at least "
                f"{MIN_REPEATS} (PRD.md R-12)"
            )
    check_deploy(chosen)
    check_engines(chosen)
    return chosen


def check_engines(chosen: dict) -> None:
    """Stop with ``TableError`` unless each TensorRT precision's build, eval, benchmark and deploy logs name one engine
    sha256, where they record one, and the TensorRT FP32 build records the flags it was built with as none."""
    for precision in TABLE_PRECISIONS:
        logs = {
            kind: chosen[(kind, precision)]
            for kind in ("build", "eval", "benchmark", DEPLOY)
            if (kind, precision) in chosen
        }
        recorded = [log["results"].get("engine_sha256") not in (None, "-") for log in logs.values()]
        if any(recorded) and not all(recorded):
            raise TableError(
                f"{PRECISION_NAMES[precision]} logs name an engine in {sum(recorded)} of {len(recorded)}; a log that "
                "names none cannot be tied to the others' engine"
            )
        hashes = {log["results"].get("engine_sha256") for log in logs.values()} - {None, "-"}
        if len(hashes) > 1:
            raise TableError(
                f"{PRECISION_NAMES[precision]} logs name {len(hashes)} engines: {', '.join(sorted(hashes))}"
            )
        build = logs.get("build")
        if precision == TENSORRT_FP32 and build is not None:
            if build["results"].get("builder_flags") != []:
                raise TableError(
                    f"{PRECISION_NAMES[precision]} build log records builder flags "
                    f"{build['results'].get('builder_flags')}, not none"
                )
            if len(hashes) != 1 or any(log["results"].get("engine_sha256") in (None, "-") for log in logs.values()):
                raise TableError(f"{PRECISION_NAMES[precision]} logs do not all name the one engine they used")


# The postprocess settings a deployment-style log shares with the main benchmark of its precision.
SHARED_SETTINGS = ("nms_iou_threshold", "top_k_per_class", "detections_per_image", "num_classes")


def check_deploy(chosen: dict) -> None:
    """Stop with ``TableError`` unless each deployment-style log ran as the main benchmark of its precision did, the
    same runtime and iteration counts, with the deploy postprocess: the deploy labels at the deploy threshold, and
    the main benchmark's NMS, top-k, per-image cap and class count."""
    deploys = [
        (precision, chosen[(DEPLOY, precision)]) for precision in TABLE_PRECISIONS if (DEPLOY, precision) in chosen
    ]
    if not deploys:
        return
    # Imported only when there are deployment-style logs: the constants live in the postprocess, which needs torch.
    from peddet_orin.postprocess import DEPLOY_LABELS, DEPLOY_SCORE_THRESHOLD

    for precision, deploy in deploys:
        name = PRECISION_NAMES[precision]
        main = chosen.get(("benchmark", precision))
        if main is None:
            raise TableError(f"{name} deployment-style log has no main benchmark log of its precision")
        for field, read in (
            ("runtime", lambda log: log["results"]["runtime"]),
            ("iterations", lambda log: log["iterations"]),
        ):
            if read(deploy) != read(main):
                raise TableError(
                    f"{name} deployment-style {field} {read(deploy)} differs from the main benchmark's {read(main)}"
                )
        settings, standard = deploy["results"]["postprocess_settings"], main["results"].get("postprocess_settings")
        if (
            settings.get("kept_labels") != list(DEPLOY_LABELS)
            or settings.get("score_threshold") != DEPLOY_SCORE_THRESHOLD
        ):
            raise TableError(
                f"{name} deployment-style log keeps labels {settings.get('kept_labels')} at score threshold "
                f"{settings.get('score_threshold')}, not {list(DEPLOY_LABELS)} at {DEPLOY_SCORE_THRESHOLD}"
            )
        if not isinstance(standard, dict):
            raise TableError(
                f"{name} main benchmark log records no postprocess settings to check the deploy run against"
            )
        differ = [key for key in SHARED_SETTINGS if settings.get(key) != standard.get(key)]
        if differ:
            raise TableError(f"{name} deployment-style {', '.join(differ)} differ from the main benchmark's")


def select_dir(runs_dir: Path) -> dict[tuple[str, str], dict]:
    """``select`` over one directory read by its newest logs, as ``runs/`` is, with the all-or-none group check."""
    chosen = select(load_logs(runs_dir))
    check_groups([(Path(runs_dir).name, chosen)], judged=False)
    return chosen


def _number(value, digits: int) -> str:
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) and not isinstance(value, bool) else str(value)


def _percent(value) -> str:
    return f"{_number(value, 0)}%" if isinstance(value, (int, float)) and not isinstance(value, bool) else str(value)


def _latency(summary: dict) -> str:
    return " / ".join(f"{summary[key]:.1f}" for key in ("p50_ms", "p90_ms", "p99_ms"))


def _device(runtime: str, precision: str) -> str:
    """A row's first cell: device, framework and precision, and the baseline the row is."""
    name = ROW_PRECISION.get(precision, PRECISION_NAMES[precision])
    return f"{DEVICE_AND_FRAMEWORK.get(runtime, runtime)} {name}{BASELINES.get(precision, '')}"


def _row(chosen: dict, precision: str) -> str:
    benchmark = chosen.get(("benchmark", precision))
    evaluation = chosen.get(("eval", precision))
    build = chosen.get(("build", precision))
    timing = benchmark["results"] if benchmark else None
    scores = evaluation["results"] if evaluation else None
    if precision == "int8":
        int8_path = build["results"]["int8_path"] if build else MISSING
    else:
        int8_path = "-"
    runtime = (timing or scores or {}).get("runtime", MISSING)
    cells = [
        _device(runtime, precision),
        _latency(timing["engine"]) if timing else MISSING,
        _number(timing["engine"]["fps"], 1) if timing else MISSING,
        _latency(timing["end_to_end"]) if timing else MISSING,
        _number(timing["end_to_end"]["fps"], 1) if timing else MISSING,
        _number(timing["avg_power_w"], 1) if timing else MISSING,
        _number(timing[ENERGY], 3) if timing else MISSING,
        _number(timing["peak_process_rss_mib"], 0) if timing else MISSING,
        _number(scores["ap"] * POINTS, 2) if scores else MISSING,
        _number(scores["ap50"] * POINTS, 2) if scores else MISSING,
        int8_path,
    ]
    return "| " + " | ".join(cells) + " |"


def _at_max(clock: dict, unit: str, per_mhz: int) -> str:
    """The governor, and how many timed samples were at the maximum, as counts."""
    ceiling = clock[f"max_{unit}"]
    top = f"{ceiling / per_mhz:.0f} MHz" if isinstance(ceiling, int) else str(ceiling)
    return f"governor `{clock['governor']}`, at max {top} in {clock['at_max_samples']} of {clock['samples']} samples"


def _clocks(results: dict) -> str:
    cpus = "; ".join(
        f"{name} {_at_max(clock, 'khz', KHZ_PER_MHZ)}" for name, clock in sorted(results["cpu_clocks"].items())
    )
    return f"GPU clock {_at_max(results['gpu_clock'], 'hz', HZ_PER_MHZ)}; CPU clocks {cpus}"


def _spread(values: list[float]) -> str:
    return f"{min(values):.2f}-{max(values):.2f} ms over {len(values)} repeats"


def _first_line(text: str) -> str:
    lines = text.strip().splitlines()
    return lines[0].strip() if lines else ""


def _notes(chosen: dict) -> list[str]:
    """State the measurement conditions and any INT8 accuracy drop over the limit."""
    notes = []
    fp16, int8 = chosen.get(("eval", "fp16")), chosen.get(("eval", "int8"))
    if fp16 and int8:
        # The drop is taken from the two APs as the table prints them, to 2 decimals, and judged as printed, so the
        # note's difference follows from the shown figures and a drop shown as 2.00 is within the limit.
        drop = round(_shown(fp16["results"]["ap"] * POINTS) - _shown(int8["results"]["ap"] * POINTS), 2)
        if drop > INT8_DROP_LIMIT_POINTS:
            notes.append(
                f"INT8 person AP is {drop:.2f} points below FP16, "
                f"more than the {INT8_DROP_LIMIT_POINTS:.0f}-point limit."
            )
        else:
            notes.append(f"INT8 person AP differs from FP16 by {-drop:+.2f} points.")
    for precision in measured(chosen):
        benchmark = chosen.get(("benchmark", precision))
        if benchmark:
            results = benchmark["results"]
            mode = " ".join(str(results["power_mode"]).split())
            name = PRECISION_NAMES[precision]
            notes.append(
                f"{name} benchmark: power mode `{mode}`, "
                f"{_clocks(results)}, "
                f"one-minute CPU load before timing: {_number(results['cpu_load_1min_before_timing'], 2)}, "
                f"GPU busy before timing: {_percent(results['gpu_busy_pct_before_timing'])}, "
                f"other GPU processes: {benchmark['other_gpu_processes']}."
            )
            notes.append(
                f"{name} p50 across repeats: engine {_spread(results['engine_p50_ms_per_repeat'])}, "
                f"end-to-end {_spread(results['end_to_end_p50_ms_per_repeat'])}."
            )
    check = chosen.get(("gpu_check", "fp32"))
    if check:
        results = check["results"]
        warning = _first_line(results["torch_warning"])
        said = (
            f'PyTorch emitted an unsupported-GPU warning at first CUDA use: "{warning}"'
            if warning
            else "PyTorch emitted no unsupported-GPU warning at first CUDA use"
        )
        notes.append(
            f"PyTorch GPU check: usable {results['gpu_torch_usable']}, device compute capability "
            f"{results['device_compute_capability']}, wheel slices {', '.join(results['arch_list'])}. "
            f"{said}; the benchmark's PyTorch backend turns TF32 off for cuDNN and matmul when it is built, and the "
            f"GPU check process set both flags itself and read back cudnn.allow_tf32 {results['cudnn_allow_tf32']} "
            f"and cuda.matmul.allow_tf32 {results['matmul_allow_tf32']}"
            + ("; the eval and benchmark logs record neither flag." if not _tf32_recorded(chosen) else ".")
        )
    return notes


def _tf32_recorded(chosen: dict) -> bool:
    """Whether any eval or benchmark log records a TF32 flag: only the GPU check's log is expected to."""
    return any(
        key in log["results"]
        for (kind, _), log in chosen.items()
        if kind == "eval" or kind.startswith("benchmark")
        for key in ("cudnn_allow_tf32", "matmul_allow_tf32")
    )


def _shown(value: float) -> float:
    """A number as the README prints it, to 2 decimals."""
    return float(f"{value:.2f}")


def _signed(delta: float, digits: int, suffix: str = "") -> str:
    """A signed difference, with no sign on a zero as printed: "+0.12", "-0.12", "0.00"."""
    text = f"{delta:+.{digits}f}"
    return f"{text[1:]}{suffix}" if float(text) == 0 else f"{text}{suffix}"


def _is_plain_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# Result fields a judged run may record or not: the table reads them only when every run has them.
OPTIONAL_RESULT_FIELDS = ("stages",)


def _median(values: list, name: str = "results"):
    """The median of numbers (an int when every value is an int), field by field for dicts.

    Dicts are taken key by key, in the first one's order. In a log's ``results``, a field in ``OPTIONAL_RESULT_FIELDS``
    that only some runs record is left out, and any other field missing from a run stops with ``TableError`` naming
    it; a nested dict whose keys differ between runs, such as a clock histogram, is "varies".

    A list named ``*_per_repeat`` holds samples and is pooled in run order. Any other list is a setting, such as
    ``builder_flags``, that a re-measure compares by equality: it is kept once when every run agrees, and runs that
    disagree stop with ``TableError``. Any other value is kept when every run agrees and is "varies" otherwise.
    """
    if all(_is_plain_number(value) for value in values):
        middle = statistics.median(values)
        return int(middle) if all(isinstance(value, int) for value in values) and middle == int(middle) else middle
    if all(isinstance(value, dict) for value in values):
        partial = sorted({key for value in values for key in value if not all(key in other for other in values)})
        if partial and name != "results":
            # A nested dict whose keys differ, such as a clock histogram, is a value the runs do not share.
            return "varies"
        required = [key for key in partial if key not in OPTIONAL_RESULT_FIELDS]
        if required:
            raise TableError(f"the judged runs disagree on which results fields they record: {', '.join(required)}")
        return {key: _median([value[key] for value in values], key) for key in values[0] if key not in partial}
    if all(isinstance(value, list) for value in values):
        if name.endswith("_per_repeat"):
            return [item for value in values for item in value]
        if any(value != values[0] for value in values):
            raise TableError(f"the judged runs disagree on {name}: {', '.join(str(value) for value in values)}")
        return list(values[0])
    return values[0] if all(value == values[0] for value in values) else "varies"


def median_chosen(runs: list[dict]) -> dict:
    """One log per kind and precision whose results are the medians over the runs; all runs must share a commit."""
    commits = sorted({log["commit"] for chosen in runs for log in chosen.values()})
    if len(commits) > 1:
        raise TableError(f"the repeat runs come from {len(commits)} commits: {', '.join(commits)}")
    keys = [key for key in runs[0] if all(key in chosen for chosen in runs)]
    medians = {}
    for key in keys:
        log = copy.deepcopy(runs[0][key])
        log["results"] = _median([chosen[key]["results"] for chosen in runs])
        medians[key] = log
    return medians


def _resolve_repeats(runs_dir: Path, repeats_dir: Path | None) -> Path | None:
    """The repo's own runs-repeat/ goes with its own runs/; any other runs directory has no repeats unless named."""
    if repeats_dir is None and Path(runs_dir).resolve() == RUNS_DIR.resolve():
        return REPEATS_DIR
    return repeats_dir


def require_quieted(path: Path, chosen: dict) -> None:
    """Stop with ``TableError`` when a judged run's host state is not quieted: such a run never enters the median
    and is parked by hand as ``run<N>-failed``, which ``repeat_dirs`` never reads."""
    state = host_state(path, chosen)
    if not state.startswith("quieted"):
        shown = state.split(";")[0]
        raise TableError(f"judged run {path.name} is not quieted ({shown}); park it as {path.name}-failed")


def judged_runs(repeats_dir: Path) -> list[tuple[Path, dict]]:
    """Each judged run with its selected logs; every one must be quieted."""
    runs = [(path, select(load_logs(path))) for path in judged_and_apart(repeats_dir)[0]]
    for path, chosen in runs:
        missing = [f"{kind} {precision}" for kind, precision in WANTED if (kind, precision) not in chosen]
        if missing:
            raise TableError(f"judged run {path.name} has no clean log for {', '.join(missing)}")
        require_quieted(path, chosen)
    check_groups([(path.name, chosen) for path, chosen in runs])
    return runs


def headline(runs_dir: Path = RUNS_DIR, repeats_dir: Path | None = None) -> tuple[dict, list[tuple[str, dict]]]:
    """The logs the headline uses: the median over the repeat runs when there are any, else ``runs_dir``'s logs."""
    repeats = _resolve_repeats(runs_dir, repeats_dir)
    runs = [(path.name, chosen) for path, chosen in judged_runs(repeats)] if repeats else []
    if not runs:
        return select_dir(runs_dir), []
    return median_chosen([chosen for _, chosen in runs]), runs


def _ranges(runs: list[tuple[str, dict]], precision: str) -> str | None:
    """One precision's min-max over the runs for the headline metrics."""
    import compare_logs  # compare_logs imports this module, so it is imported here, at use.

    parts = []
    for kind in compare_logs.KINDS:
        if not all((kind, precision) in chosen for _, chosen in runs):
            continue
        for metric, read in compare_logs.METRICS[kind]:
            if metric in compare_logs.REPORTED_ONLY:
                continue
            values = [read(chosen[(kind, precision)]["results"]) for _, chosen in runs]
            if all(_is_plain_number(value) for value in values):
                parts.append(f"{metric} {_range(values, 2)}")
    return f"{PRECISION_NAMES[precision]} min-max over the {len(runs)} runs: {', '.join(parts)}." if parts else None


def _benchmarks(chosen: dict) -> list[dict]:
    return [chosen[key]["results"] for precision in measured(chosen) if (key := ("benchmark", precision)) in chosen]


def _maxima(results: dict) -> tuple:
    """A benchmark's GPU maximum clock and each CPU policy's, as its clock record gives them."""
    return (
        results["gpu_clock"]["max_hz"],
        tuple(sorted((name, clock["max_khz"]) for name, clock in results["cpu_clocks"].items())),
    )


def power_mode_sentence(runs: list[tuple[str, dict]], earlier: dict) -> str:
    """Whether the judged runs' power mode was read, and, when it was not, the clock maxima the logs hold as
    evidence, against the earlier run's; stops when any judged benchmark's maxima differ from the earlier run's."""
    judged = [results for _, chosen in runs for results in _benchmarks(chosen)]
    modes = sorted({" ".join(str(results["power_mode"]).split()) for results in judged})
    if UNREADABLE not in modes:
        return f"The judged runs' power mode, as `nvpmodel -q` reported it: {', '.join(f'`{m}`' for m in modes)}."
    before = _benchmarks(earlier)
    earlier_maxima = sorted({_maxima(results) for results in before})
    earlier_modes = sorted({" ".join(str(results["power_mode"]).split()) for results in before})
    if len(earlier_maxima) != 1 or any(_maxima(results) != earlier_maxima[0] for results in judged):
        raise TableError("a judged benchmark's GPU or CPU maximum clock differs from the earlier run's")
    unread = sum(" ".join(str(results["power_mode"]).split()) == UNREADABLE for results in judged)
    gpu, cpus = earlier_maxima[0]
    policies = ", ".join(f"{name} {khz / KHZ_PER_MHZ:.0f} MHz" for name, khz in cpus)
    return (
        f"The judged runs' power mode was not read: {unread} of their {len(judged)} benchmark logs record "
        f"`{UNREADABLE}`, which a log records when `nvpmodel` is not found on PATH or `nvpmodel -q` fails, and "
        f"the host's run script adds no system sbin directory to PATH. The evidence the logs hold is the "
        f"clock maxima of every judged benchmark: GPU {gpu / HZ_PER_MHZ:.0f} MHz, CPU {policies}, the same as in "
        f"each of the earlier run's {len(before)} benchmarks, whose power mode reads "
        f"{', '.join(f'`{mode}`' for mode in earlier_modes)}."
    )


def _other_runs_note(runs: list[tuple[str, dict]], repeats_dir: Path | None) -> list[str]:
    """For the repo's own runs-repeat/ only: the min-max notes cover the judged runs, not the other complete runs."""
    if not runs or repeats_dir is None or Path(repeats_dir).resolve() != REPEATS_DIR.resolve():
        return []
    return [
        f"These are the {len(runs)} judged runs only; other complete runs fall outside some of these ranges "
        "(Provenance)."
    ]


def superseded_int8(repeats_dir: Path | None) -> list[dict]:
    """The newest clean INT8 eval log of each superseded run, for the repo's own runs-repeat/ only."""
    if repeats_dir is None or Path(repeats_dir).resolve() != REPEATS_DIR.resolve() or not SUPERSEDED_DIR.is_dir():
        return []
    found = []
    for path in sorted(path for path in SUPERSEDED_DIR.iterdir() if re.fullmatch(r"run[0-9]+", path.name)):
        evals = [
            log
            for log in load_logs(path)
            if log["kind"] == "eval" and log["precision"] == "int8" and log.get("dirty") is False
        ]
        if evals:
            found.append(max(evals, key=lambda log: log["end_utc"]))
    return found


def _ap_range(aps: list[float], count: int, what: str) -> str:
    shown = sorted({f"{ap * POINTS:.2f}" for ap in aps})
    return (
        f"{shown[0]} in each of the {count} {what}"
        if len(shown) == 1
        else (f"{shown[0]}-{shown[-1]} across the {count} {what}")
    )


def attempt_int8(repeats_dir: Path | None) -> list[tuple[str, dict]]:
    """Each attempt under runs-attempts/ that built and scored an INT8 engine: its directory name and its newest clean
    INT8 eval log, for the repo's own runs-repeat/ only."""
    if repeats_dir is None or Path(repeats_dir).resolve() != REPEATS_DIR.resolve() or not ATTEMPTS_DIR.is_dir():
        return []
    found = []
    for path in sorted(path for path in ATTEMPTS_DIR.iterdir() if path.is_dir()):
        evals = [
            log
            for log in load_logs(path)
            if log["kind"] == "eval" and log["precision"] == "int8" and log.get("dirty") is False
        ]
        if evals:
            found.append((path.name, max(evals, key=lambda log: log["end_utc"])))
    return found


def int8_ap_sentence(
    runs: list[tuple[str, dict]], earlier: dict, superseded: list[dict] = (), attempts: list[tuple[str, dict]] = ()
) -> str:
    """INT8 person AP in the judged runs, the superseded runs and the earlier run; each run builds its own engine."""
    judged = [chosen[("eval", "int8")]["results"]["ap"] for _, chosen in runs]
    parts = [_ap_range(judged, len(runs), "judged runs")]
    if superseded:
        commits = sorted({log["commit"][:7] for log in superseded})
        at = ", ".join(f"`{commit}`" for commit in commits)
        parts.append(
            _ap_range([log["results"]["ap"] for log in superseded], len(superseded), f"superseded runs at {at}")
        )
    before = earlier.get(("eval", "int8"))
    if before:
        parts.append(f"{before['results']['ap'] * POINTS:.2f} in the earlier run")
    shown = parts[0] if len(parts) == 1 else f"{', '.join(parts[:-1])} and {parts[-1]}"
    sentence = (
        f"INT8 person AP is {shown}; each run builds its own INT8 engine, so each score comes from a separate build."
    )
    scores = {f"{ap * POINTS:.2f}" for ap in judged} | {f"{log['results']['ap'] * POINTS:.2f}" for log in superseded}
    if superseded and len(scores) > 1:
        sentence += " Why the superseded runs score differently from the judged runs is not known."
    if attempts:
        builds = ", ".join(
            f"{log['results']['ap'] * POINTS:.2f} in `runs-attempts/{name}/` at `{log['commit'][:7]}`"
            for name, log in attempts
        )
        sentence += f" The attempts' own INT8 builds scored {builds}."
    return sentence


def provenance(runs: list[tuple[str, dict]]) -> tuple[str, str]:
    """The one commit and the one peddet-orin version that every judged run's logs record."""
    logs = [log for _, chosen in runs for log in chosen.values()]
    commits = sorted({log["commit"] for log in logs})
    versions = sorted({str(log.get("environment", {}).get("peddet_orin", MISSING)) for log in logs})
    if len(commits) != 1 or len(versions) != 1:
        raise TableError(
            f"the judged runs record {len(commits)} commits and {len(versions)} package versions: "
            f"{', '.join(commits + versions)}"
        )
    return commits[0], versions[0]


def build_block(runs_dir: Path = RUNS_DIR, repeats_dir: Path | None = None) -> str:
    """Render the full results block, markers excluded. Raises ``TableError`` if the logs disagree.

    With repeat runs, each cell is the median over them, the notes give each precision's min-max, and each run's
    benchmark conditions are listed under its name.
    """
    chosen, runs = headline(runs_dir, repeats_dir)
    divider = "|" + "---|" * HEADER.count(" | ") + "---|"
    rows = [_row(chosen, precision) for precision in measured(chosen)]
    pending = [] if TENSORRT_FP32 in measured(chosen) else [TENSORRT_FP32_PENDING]
    if not runs:
        notes = [f"- {note}" for note in [*pending, *_notes(chosen)]]
        return "\n".join([HEADER, divider, *rows, "", *notes]).strip()
    commit, version = provenance(runs)
    notes = [
        f"Each cell is the median over the n = {len(runs)} quieted runs in `runs-repeat/` "
        f"({', '.join(n for n, _ in runs)}),"
        f" this release's count; 0.2.0 plans 5 or more runs.",
        f"The judged runs were made at commit `{commit[:7]}` with package version {version}, as their logs record.",
        "Memory, swap and temperature are recorded for the judged runs and the superseded runs 3-5, over each whole "
        "benchmark job, warm-up included; sampler files are also kept, not tabulated, for run3-attempt2, "
        "run6-window1, the trial's first attempt and the unquieted pass (`runs-unquieted/pass1/sysmon/`); the "
        "earlier run in `runs/` has no such record.",
        *pending,
        *[note for note in _notes(chosen) if note.startswith("INT8 person AP")],
        int8_ap_sentence(
            runs,
            select_dir(runs_dir),
            superseded_int8(_resolve_repeats(runs_dir, repeats_dir)),
            attempt_int8(_resolve_repeats(runs_dir, repeats_dir)),
        ),
        power_mode_sentence(runs, select_dir(runs_dir)),
        *[line for precision in measured(chosen) if (line := _ranges(runs, precision))],
        *_other_runs_note(runs, _resolve_repeats(runs_dir, repeats_dir)),
    ]
    for name, run in runs:
        notes += [f"{name}: {note}" for note in _notes(run) if not note.startswith("INT8 person AP")]
    return "\n".join([HEADER, divider, *rows, "", *[f"- {note}" for note in notes]]).strip()


def _than(a: float, b: float, more: str, less: str, same: str = "the same as") -> str:
    """``more`` when a > b, ``less`` when a < b, else ``same``: each call passes the words that fit its sentence."""
    return more if a > b else less if a < b else same


def tolerance_sentence(chosen: dict) -> str:
    """One sentence or two on R-11's relative tolerances against the INT8 to FP16 difference, for both latency
    metrics, never empty. R-11 lets each engine's p50 move by the tolerance t on its own (compare_logs.judge), so
    with r = slower / faster the order is fixed by R-11 only when r > (1 + t) / (1 - t). Three cases per metric:
    r - 1 < t (the tolerance is wider), t <= r - 1 <= the bound (each may move t, so the order can still flip),
    and r beyond the bound. compare_logs.EPSILON is the same slack at each edge."""
    import compare_logs

    fp16, int8 = chosen[("benchmark", "fp16")]["results"], chosen[("benchmark", "int8")]["results"]
    unordered, beyond = [], []
    metrics = (("engine_p50_ms", "engine", "engine"), ("end_to_end_p50_ms", "end_to_end", "end-to-end"))
    for metric, part, name in metrics:
        a, b = int8.get(part, {}).get("p50_ms"), fp16.get(part, {}).get("p50_ms")
        if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in (a, b)):
            raise TableError(f"the INT8 and FP16 {name} p50 must both be positive numbers, not {a!r} and {b!r}")
        gap = max(a, b) / min(a, b) - 1
        # The case is decided on the medians; the percentage printed beside the two two-decimal figures is computed
        # from those figures, so a reader who divides them gets the printed value.
        shown_a, shown_b = _shown(a), _shown(b)
        printed = max(shown_a, shown_b) / min(shown_a, shown_b) - 1 if min(shown_a, shown_b) > 0 else gap
        tolerance = compare_logs.TOLERANCES[metric]["relative"]
        bound = (1 + tolerance) / (1 - tolerance) - 1
        if gap < tolerance - compare_logs.EPSILON:
            unordered.append(
                f"the {name} p50 tolerance, {tolerance:.0%}, is wider than their {printed:.1%} difference, "
                "computed from the rounded figures shown as the slower over the faster"
            )
        elif gap <= bound + compare_logs.EPSILON:
            unordered.append(f"the {name} p50 differs by {printed:.1%}, but R-11 lets each move {tolerance:.0%}")
        else:
            beyond.append(
                f"the {name} p50 by {printed:.1%}, past the {bound:.1%} the two {tolerance:.0%} tolerances allow"
            )
    parts = []
    if unordered:
        parts.append(
            f"R-11 cannot order INT8 and FP16: {' and '.join(unordered)}, so a re-measure within the "
            "tolerances does not confirm which of the two is faster."
        )
    if beyond:
        parts.append(f"INT8 and FP16 differ by more than R-11's tolerances let either move: {' and '.join(beyond)}.")
    return " ".join(parts)


def _ceil_percent(fraction: float) -> str:
    """A fraction as a percentage to one decimal, rounded up, so "at most" it is never below the value."""
    return f"{math.ceil(fraction * 1000 - 1e-9) / 10:.1f}"


def wheel_warning(chosen: dict) -> str | None:
    """The line of the PyTorch GPU check's recorded warning that says the installed wheel does not support the GPU,
    up to its first full stop; the warning's first line when no line says so; ``None`` when nothing was recorded."""
    check = chosen.get(("gpu_check", "fp32"))
    text = check["results"].get("torch_warning") if check else None
    lines = [line.strip() for line in str(text or "").splitlines() if line.strip()]
    if not lines:
        return None
    unsupported = [line for line in lines if re.search(r"\bsupports? this GPU\b", line)]
    line = (unsupported or lines)[0]
    return line.split(". ")[0].rstrip(".") + "."


def builder_flags(flags) -> list[str]:
    """A build log's ``builder_flags``, a list or a comma-separated string, once each in the order first recorded."""
    items = flags.split(",") if isinstance(flags, str) else list(flags or [])
    return list(dict.fromkeys(str(flag).strip() for flag in items if str(flag).strip()))


def _summary_note(chosen: dict, precision: str, runtime: str) -> str:
    """What a summary row's cells need beside them, as the logs record it: the PyTorch wheel's unsupported-GPU warning
    on a PyTorch GPU row, and the builder flags on a row whose build log records them."""
    notes = []
    warning = wheel_warning(chosen) if runtime == "pytorch-cuda" else None
    if warning:
        notes.append(f'PyTorch warned at first CUDA use: "{warning}"')
    build = chosen.get(("build", precision))
    if build is not None and "builder_flags" in build["results"]:
        flags = builder_flags(build["results"]["builder_flags"])
        notes.append(f"TensorRT builder flags {', '.join(flags) if flags else 'none'}")
    return "; ".join(notes).replace("|", "\\|") or "-"


def postprocess_share(results: dict) -> str:
    """A benchmark's postprocess p50 as a percent of its end-to-end p50, to one decimal, rounded to nearest."""
    part = results.get("stages", {}).get("postprocess", {}).get("p50_ms")
    whole = results.get("end_to_end", {}).get("p50_ms")
    if not (_is_plain_number(part) and _is_plain_number(whole) and whole > 0):
        return MISSING
    return f"{part / whole * 100:.1f}%"


ROUNDING_SENTENCE = (
    "The millisecond and watt cells are rounded to one decimal; the ranges in the notes below are given to two, so "
    "a cell can read just outside the range of the runs it is the median of."
)


def build_summary_block(runs_dir: Path = RUNS_DIR, repeats_dir: Path | None = None) -> str:
    """The README's opening summary: engine and end-to-end p50 and person AP per precision, from the same median as
    the results table, and the share of a frame the engine takes. The board and model names are fixed text, as in
    the table's header; every number comes from the logs."""
    chosen, runs = headline(runs_dir, repeats_dir)
    basis = (
        f"the median of the {len(runs)} judged runs at commit `{provenance(runs)[0][:7]}`"
        if runs
        else "the newest clean logs in `runs/`"
    )
    rows = []
    shares = []
    for precision in measured(chosen):
        if ("benchmark", precision) not in chosen or ("eval", precision) not in chosen:
            continue
        timing = chosen[("benchmark", precision)]["results"]
        scores = chosen[("eval", precision)]["results"]
        runtime = timing.get("runtime", MISSING)
        deploy = chosen.get((DEPLOY, precision))
        rows.append(
            f"| {_device(runtime, precision)} | {_number(timing['engine']['p50_ms'], 1)} | "
            f"{_number(timing['end_to_end']['p50_ms'], 1)} | "
            f"{_number(deploy['results']['end_to_end']['p50_ms'], 1) if deploy else MISSING} | "
            f"{_number(scores['ap'] * POINTS, 2)} | {postprocess_share(timing)} | "
            f"{_summary_note(chosen, precision, runtime)} |"
        )
        shares.append(timing["engine"]["p50_ms"] / timing["end_to_end"]["p50_ms"])
    timed = [precision for precision in measured(chosen) if ("benchmark", precision) in chosen]
    settings = chosen[("benchmark", timed[0])]["results"].get("postprocess_settings", {}) if timed else {}
    governors = sorted(
        {
            str(policy.get("governor"))
            for precision in timed
            for policy in chosen[("benchmark", precision)]["results"].get("cpu_clocks", {}).values()
            if isinstance(policy, dict)
        }
    )
    clocks = (
        f"; the CPU clocks were not locked, so the end-to-end figures are measurements under the `{governors[0]}` "
        "governor"
        if len(governors) == 1
        else ""
    )
    shown = (
        f" (score threshold {settings['score_threshold']}, {settings['num_classes']} classes)"
        if {"score_threshold", "num_classes"} <= set(settings)
        else ""
    )
    deploys = [chosen[(DEPLOY, precision)]["results"] for precision in timed if (DEPLOY, precision) in chosen]
    kept = deploys[0].get("postprocess_settings", {}) if deploys else {}
    deployed = (
        f" The deploy-style column is each precision's `{DEPLOY}` log, the same frames with the postprocess the "
        f"deployment-style block gives, keeping labels {', '.join(str(label) for label in kept['kept_labels'])} at "
        f"score threshold {kept['score_threshold']:g}; no accuracy is measured at that setting."
        if {"kept_labels", "score_threshold"} <= set(kept)
        else ""
    )
    return "\n".join(
        [
            "Person detection with torchvision's SSDLite320 MobileNetV3-Large and its COCO weights on a Jetson Orin "
            f"Nano Super, batch size 1; {basis}:",
            "",
            "| Device and precision | Engine p50 (ms) | End-to-end p50, evaluation setting (ms) | "
            "End-to-end p50, deploy-style (ms) | Person AP@[.5:.95], evaluation setting | "
            "Postprocess share of end-to-end p50, evaluation setting | From the logs |",
            "|---|---|---|---|---|---|---|",
            *rows,
            "",
            (ROUNDING_SENTENCE + " " if runs else "")
            + f"The engine is at most {_ceil_percent(max(shares, default=0))}% of a frame's end-to-end p50 "
            "at the evaluation setting in the median cells. "
            "The rest is image decoding, "
            f"preprocessing and the postprocess on the CPU, at torchvision's evaluation setting{shown}, so the "
            f"end-to-end time is set by the CPU, not the engine{clocks}.{deployed}",
        ]
    )


def build_int8_block(runs_dir: Path = RUNS_DIR, repeats_dir: Path | None = None) -> str:
    """The INT8 against FP16 comparison, in words and numbers taken from the headline's logs."""
    chosen, runs = headline(runs_dir, repeats_dir)
    needed = [("benchmark", "fp16"), ("benchmark", "int8"), ("eval", "fp16"), ("eval", "int8")]
    if any(key not in chosen for key in needed):
        return "The INT8 and FP16 logs needed for this comparison are not all present."
    fp16, int8 = chosen[("benchmark", "fp16")]["results"], chosen[("benchmark", "int8")]["results"]
    e16, e8 = fp16["engine"]["p50_ms"], int8["engine"]["p50_ms"]
    t16, t8 = fp16["end_to_end"]["p50_ms"], int8["end_to_end"]["p50_ms"]
    opening = f"Over the median of the {len(runs)} quieted runs" if runs else "In this run"
    d16 = chosen[("eval", "fp16")]["results"]["detections"]
    d8 = chosen[("eval", "int8")]["results"]["detections"]
    return (
        f"{opening}, the INT8 engine p50 is {_than(e8, e16, 'higher than', 'lower than')} FP16's, "
        f"{e8:.2f} against {e16:.2f} ms, and its end-to-end p50 is {_than(t8, t16, 'higher than', 'lower than')} "
        f"FP16's, {t8:.2f} against {t16:.2f} ms; the notes give each run's own figures. "
        f"The FP16 engine p50 is {_printed_share(e16, t16)}% of its "
        f"end-to-end p50; the rest is image decoding, preprocessing and postprocessing on the CPU. INT8 yields "
        f"{_than(d8, d16, 'more', 'fewer', 'as many')} person detections after NMS on val2017 "
        f"{'as' if d8 == d16 else 'than'} FP16, {d8} against {d16}, "
        f"the medians of the judged runs' `detections` counts in the eval logs."
        + (
            f" Whether {_than(d8, d16, 'more', 'fewer')} detections give the postprocess "
            f"{_than(d8, d16, 'more', 'less')} work during the benchmark is a hypothesis: no profile here separates "
            f"it from run-to-run variation, and those counts are from the eval over all of val2017, while the "
            f"benchmark times the first 200 of its images by name (`IMAGE_POOL_SIZE` in `benchmark.py`), whose "
            f"detection counts no log records."
            if d8 != d16
            else ""
        )
        + (f" {sentence}" if (sentence := tolerance_sentence(chosen)) else "")
    )


def _deploy_settings(runs: list[dict]) -> dict:
    """The postprocess settings every deployment-style log records; they must agree across logs and runs."""
    settings = [
        log["results"]["postprocess_settings"] for chosen in runs for key, log in chosen.items() if key[0] == DEPLOY
    ]
    if any(item != settings[0] for item in settings):
        raise TableError("the deployment-style benchmark logs record different postprocess settings")
    return settings[0]


def deploy_repeat_lines(chosen: dict, runs: int) -> list[str]:
    """Each precision's deploy end-to-end p50 min-max over the per-repeat p50s its logs record, pooled over the judged
    runs, and a sentence when the FP16 and INT8 ranges overlap; none when they do not."""
    over = f" of the {runs} judged runs" if runs else ""
    lines, repeats = [], {}
    for precision in TABLE_PRECISIONS:
        log = chosen.get((DEPLOY, precision))
        values = log["results"].get("end_to_end_p50_ms_per_repeat") if log else None
        if not values or not all(_is_plain_number(value) for value in values):
            continue
        repeats[precision] = values
        lines.append(
            f"{DEPLOY_RANGE_NAMES.get(precision, PRECISION_NAMES[precision])} deploy end-to-end p50 across "
            f"repeats: {_spread(values)}{over}."
        )
    if "fp16" in repeats and "int8" in repeats:
        r16, r8 = repeats["fp16"], repeats["int8"]
        if max(min(r16), min(r8)) <= min(max(r16), max(r8)):
            lines.append(
                f"FP16 and INT8 deploy end-to-end p50 ranges overlap ({_range(r16, 2)} ms vs {_range(r8, 2)} ms), "
                "so their order is not settled by these runs."
            )
    return lines


def build_deploy_block(runs_dir: Path = RUNS_DIR, repeats_dir: Path | None = None) -> str:
    """The deployment-style benchmark per precision: end-to-end latency, FPS, power and energy per frame, and the
    postprocess settings its logs record. It is shown, not judged by R-11."""
    chosen, runs = headline(runs_dir, repeats_dir)
    precisions = [precision for precision in TABLE_PRECISIONS if (DEPLOY, precision) in chosen]
    if not precisions:
        return DEPLOY_PENDING
    rows = []
    for precision in precisions:
        results = chosen[(DEPLOY, precision)]["results"]
        main = chosen[("benchmark", precision)]["results"]
        cells = [
            _device(results["runtime"], precision),
            _latency(results["end_to_end"]),
            _number(results["end_to_end"]["fps"], 1),
            _number(results["avg_power_w"], 1),
            _number(results[ENERGY], 3),
            _number(results["stages"]["postprocess"]["p50_ms"], 2) if "stages" in results else MISSING,
            _number(main["stages"]["postprocess"]["p50_ms"], 2) if "stages" in main else MISSING,
        ]
        rows.append("| " + " | ".join(cells) + " |")
    settings = _deploy_settings([run for _, run in runs] or [chosen])
    labels = ", ".join(str(label) for label in settings["kept_labels"])
    opening = f"Each cell is the median over the {len(runs)} judged runs" if runs else "Each cell is from one run"
    return "\n".join(
        [
            f"{opening}, from the `{DEPLOY}` logs, which the results table and R-11 never use.",
            "",
            DEPLOY_HEADER,
            "|" + "---|" * (DEPLOY_HEADER.count(" | ") + 1),
            *rows,
            "",
            f"- Postprocess, as the logs record it: labels kept {labels} (COCO category 1, person), score threshold "
            f"{settings['score_threshold']:g}, NMS IoU threshold {settings['nms_iou_threshold']:g}, top-k "
            f"{settings['top_k_per_class']} per class, at most {settings['detections_per_image']} detections per "
            f"image, over {settings['num_classes']} classes. The score threshold is a fixed midpoint; "
            "the author's record is that it was set before any deployment-style run and not tuned on the results. "
            "The other settings are the main benchmark's of the same precision.",
            "- Only end-to-end figures and the postprocess stage are shown: the postprocess runs after the engine, "
            "whose time the results table gives. The main benchmark's postprocess p50, from its own log, stands "
            "beside the deploy run's. No recall or AP is reported at this threshold.",
            "- Each deployment-style log ran with the runtime and iteration counts of the main benchmark of its "
            "precision, which the script checks. The gate and sampler tables below list the deployment-style jobs' "
            "gates and samples beside the main jobs'.",
            *[f"- {line}" for line in deploy_repeat_lines(chosen, len(runs))],
        ]
    )


def _stage_kinds_carry_stages(chosen: dict, precision: str) -> bool:
    return all("stages" in chosen.get((kind, precision), {}).get("results", {}) for kind in ("benchmark", DEPLOY))


def _stage_p50s(runs: list[dict], kind: str, stage: str, precisions: list[str]) -> list[float]:
    return [run[(kind, precision)]["results"]["stages"][stage]["p50_ms"] for run in runs for precision in precisions]


def build_stage_block(runs_dir: Path = RUNS_DIR, repeats_dir: Path | None = None) -> str:
    """Each stage's p50 per precision, one table per benchmark kind, and how the stages both kinds share differ
    between them. It is shown, not judged by R-11."""
    chosen, runs = headline(runs_dir, repeats_dir)
    precisions = [precision for precision in TABLE_PRECISIONS if _stage_kinds_carry_stages(chosen, precision)]
    if not precisions:
        return STAGES_PENDING
    opening = f"Each cell is the median over the {len(runs)} judged runs" if runs else "Each cell is from one run"
    lines = [
        f"{opening} of one stage's p50, from the `stages` each benchmark log records, in the order a frame runs them."
    ]
    for kind in ("benchmark", DEPLOY):
        threshold = chosen[(kind, precisions[0])]["results"]["postprocess_settings"]["score_threshold"]
        lines += ["", f"The `{kind}` logs, score threshold {threshold:g}:", "", STAGES_HEADER]
        lines.append("|" + "---|" * (STAGES_HEADER.count(" | ") + 1))
        for precision in precisions:
            results = chosen[(kind, precision)]["results"]
            cells = [_device(results["runtime"], precision)]
            cells += [_number(results["stages"][stage]["p50_ms"], 2) for stage in STAGES]
            cells.append(_number(results["end_to_end"]["p50_ms"], 2))
            lines.append("| " + " | ".join(cells) + " |")
    each_run = [run for _, run in runs] or [chosen]
    shared = []
    for stage in ("decode", "preprocess"):
        main, deploy = (_stage_p50s(each_run, kind, stage, precisions) for kind in ("benchmark", DEPLOY))
        above = ", each `benchmark` value above every deploy one" if min(main) > max(deploy) else ""
        shared.append(f"{stage} p50 {_range(main, 2)} ms against {_range(deploy, 2)} ms{above}")
    first_name, first = runs[0] if runs else ("the run", chosen)
    example = "fp16" if "fp16" in precisions else precisions[0]
    decode = [first[(kind, example)]["results"]["stages"]["decode"]["p50_ms"] for kind in ("benchmark", DEPLOY)]
    lines += [
        "",
        "- A stage's p50 is the median of that stage's own times, so a row's stage p50s need not add up to its "
        "end-to-end p50; the stage means in each log do add up to its end-to-end mean, which the log check requires.",
        f"- Decode and preprocess run the same steps in both kinds, yet their times differ between them: in the "
        f"`benchmark` logs against the `{DEPLOY}` logs, over the {len(each_run)} runs and {len(precisions)} "
        f"precisions, {'; '.join(shared)}. In {first_name}, {PRECISION_NAMES[example]}'s decode p50 is "
        f"{decode[0]:.2f} ms in its `benchmark` log and {decode[1]:.2f} ms in its `{DEPLOY}` log. The logs do not "
        "say why, so stage times are not summed across the two kinds.",
    ]
    return "\n".join(lines)


def repeat_dirs(repeats_dir: Path = REPEATS_DIR) -> list[Path]:
    """The further runs' log directories in name order, ``run<digits>`` only: failed and attempt dirs are never read."""
    if not repeats_dir.is_dir():
        return []
    return sorted(path for path in repeats_dir.iterdir() if path.is_dir() and re.fullmatch(r"run[0-9]+", path.name))


def is_recorded(run_dir: Path) -> bool:
    """A run is recorded when it carries the memory, swap and temperature samples of its GPU jobs."""
    return (run_dir / "sysmon").is_dir()


def judged_and_apart(repeats_dir: Path) -> tuple[list[Path], list[Path]]:
    """The judged runs are the recorded ones when any run is recorded, else every run; the rest are shown apart."""
    runs = repeat_dirs(repeats_dir)
    recorded = [path for path in runs if is_recorded(path)]
    if not recorded:
        return runs, []
    return recorded, [path for path in runs if not is_recorded(path)]


def _samples(path: Path) -> list[dict[str, str]]:
    """The ``SYS`` lines of one sysmon file, each as its key=value fields.

    The file's first line must be ``SYSMON sha256=<hash>`` naming one of ``SAMPLER_SHA256S``.
    """
    lines = path.read_text().splitlines()
    first = lines[0].split() if lines else []
    named = {field.split("=", 1)[1] for field in first if field.startswith("sha256=")}
    if first[:1] != ["SYSMON"] or len(named) != 1 or not named <= SAMPLER_SHA256S:
        raise TableError(f"sampler file {path.name} of {path.parent.parent.name} does not name the recorded sampler")
    rows = []
    for line in lines[1:]:
        fields = line.split()
        if fields[:1] == ["SYS"] and len(fields) > 1:
            row = dict(field.split("=", 1) for field in fields[2:] if "=" in field)
            row["utc"] = fields[1]
            rows.append(row)
    return rows


def system_record(run_dir: Path, precisions: tuple[str, ...] | list[str] = PRECISIONS) -> dict[str, dict]:
    """Per benchmark job of a recorded run: swap used at its start, its swap-out delta, its lowest available memory
    and the highest reading of each thermal zone, from ``sysmon/*bench_<precision>.txt``."""
    record = {}
    for precision in precisions:
        files = sorted((run_dir / "sysmon").glob(f"*bench_{precision}.txt"))
        rows = _samples(files[0]) if len(files) == 1 else []
        if not rows:
            continue

        def number(row: dict, key: str) -> int | None:
            value = row.get(key, "")
            return int(value) if value.isdigit() else None

        first, last = rows[0], rows[-1]
        start, end = number(first, "pswpout"), number(last, "pswpout")
        memory = [value for row in rows if (value := number(row, "mem_available_kb")) is not None]
        zones = sorted({key for row in rows for key in row if key.endswith("_mc")})
        record[precision] = {
            "samples": len(rows),
            "swap_used_kb_at_start": number(first, "swap_used_kb"),
            # One row is no interval: with no second reading the delta is unknown, not zero.
            "pswpout_delta": end - start if len(rows) > 1 and start is not None and end is not None else None,
            "min_mem_available_mib": min(memory) // 1024 if memory else None,
            "max_temp_c": {
                zone[: -len("_mc")]: max(int(row[zone]) for row in rows if row.get(zone, "").isdigit()) / 1000
                for zone in zones
                if any(row.get(zone, "").isdigit() for row in rows)
            },
        }
    return record


def job_memory(run_dir: Path) -> list[tuple[str, int | None, int | None]]:
    """Per GPU job of a recorded run, in name order: the job, its lowest available memory in MiB over the samples
    taken during it, and its swap-out delta from its first sample to its last, from ``sysmon/<job>.txt``."""
    jobs = []
    for path in sorted((run_dir / "sysmon").glob("*.txt")):
        rows = _samples(path)
        memory = [int(row["mem_available_kb"]) for row in rows if row.get("mem_available_kb", "").isdigit()]
        counts = [int(row["pswpout"]) for row in rows if row.get("pswpout", "").isdigit()]
        job = path.stem.split("-", 1)[1] if "-" in path.stem else path.stem
        jobs.append((job, min(memory) // 1024 if memory else None, counts[-1] - counts[0] if counts else None))
    return jobs


def ram_lines(runs: list[Path]) -> list[str]:
    """Each judged run's GPU jobs with their lowest available memory and pages swapped out, and one sentence: RAM
    was not a constraint, or each job that swapped pages out, with its count."""
    rows, lowest, swapped, unread = [], [], [], []
    for path in runs:
        for job, memory, delta in job_memory(path):
            rows.append(
                f"| {path.name} | {job} | {MISSING if memory is None else memory} "
                f"| {MISSING if delta is None else delta} |"
            )
            if memory is None or delta is None:
                unread.append(f"{path.name} {job}")
                continue
            lowest.append(memory)
            if delta > 0:
                swapped.append(f"{path.name} {job} swapped out {delta} pages")
    if not rows:
        return []
    numbers = [int(path.name.removeprefix("run")) for path in runs]
    if len(numbers) == 1:
        names = f"run {numbers[0]}"
    elif numbers == list(range(numbers[0], numbers[-1] + 1)):
        names = f"runs {numbers[0]}-{numbers[-1]}"
    else:
        names = "runs " + ", ".join(str(number) for number in numbers)
    if unread:
        verdict = f"Available memory or swap-outs could not be read for {', '.join(unread)}."
    elif swapped:
        verdict = "; ".join(swapped) + "."
    else:
        verdict = (
            f"RAM was not a constraint in {names}: the lowest available memory during any job was "
            f"{min(lowest)} MiB, and 0 pages were swapped out."
        )
    return [
        "",
        "Each judged run's GPU jobs, from the samples taken during each job, from its start to its end:",
        "",
        "| Run | Job | Lowest available memory (MiB) | Pages swapped out |",
        "|---|---|---|---|",
        *rows,
        "",
        verdict,
    ]


def sampler_intervals(runs: list[Path]) -> set[str]:
    """Every ``interval_s`` value named by the judged runs' sysmon header lines."""
    found = set()
    for path in runs:
        for file in (path / "sysmon").glob("*.txt"):
            first = file.read_text().splitlines()[:1]
            fields = first[0].split() if first else []
            found |= {field.split("=", 1)[1] for field in fields if field.startswith("interval_s=")}
    return found


def first_sample(run_dir: Path) -> dict[str, str] | None:
    """The run's first memory, swap and temperature sample: the first SYS line of its earliest GPU job."""
    files = sorted((run_dir / "sysmon").glob("*.txt"), key=lambda path: (_samples(path) or [{}])[0].get("utc", ""))
    for path in files:
        rows = _samples(path)
        if rows:
            return rows[0]
    return None


def _swap_clean(record: dict[str, dict], precisions: list[str]) -> bool:
    """Swap used 0 at each benchmark job's start and no page swapped out during it, for every measured precision.

    A precision missing from the record is not clean either; ``host_state`` names it as missing before calling this.
    """
    return set(record) == set(precisions) and all(
        entry["swap_used_kb_at_start"] == 0 and entry["pswpout_delta"] == 0 for entry in record.values()
    )


# The QUIET gate's load bound: the gate requires load1 below it after a 120 s settle. Every committed QUIET try
# line names the bound its gate used, and a line naming another bound stops the script, so the label and the gate
# cannot drift apart.
QUIET_LOAD_BOUND = 1.0


def _quiet_gates(path: Path) -> dict[str, list[str]]:
    """Each gate's verdicts in a run's ``quiet.txt``, from "QUIET <gate> try=..." and "QUIET <gate> PASS|FAIL" lines."""
    gates: dict[str, list[str]] = {}
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) >= 3 and fields[0] == "QUIET":
            gates.setdefault(fields[1], [])
            if fields[2] in ("PASS", "FAIL"):
                gates[fields[1]].append(fields[2])
            else:
                bounds = [field.split("=", 1)[1] for field in fields if field.startswith("bound=")]
                if len(bounds) != 1 or float(bounds[0]) != QUIET_LOAD_BOUND:
                    raise TableError(f"{path.parent.name}/quiet.txt names a load bound other than {QUIET_LOAD_BOUND}")
    return gates


# The QUIET try-line fields that each judged gate must show, as (field, value it must equal, what it counts).
GATE_ZEROS = (
    ("held_active", "0", "scheduled jobs or path units active other than the ones allowed by name"),
    ("scopes_over", "0", "other processes over their CPU budget or not allowed"),
    (
        "busy_services",
        "0",
        "of the 3 watched host services active (2 of the host's job services and the window's own release)",
    ),
    ("swap_used_kb", "0", "kB of swap used"),
    ("pswpout_delta", "0", "pages swapped out during the settle"),
)


def _passing_tries(path: Path) -> list[dict[str, str]]:
    """The fields of the try line just before each PASS in a run's ``quiet.txt``, with the gate's name."""
    found, last = [], None
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) >= 3 and fields[0] == "QUIET":
            if fields[2] == "PASS" and last is not None and last["gate"] == fields[1]:
                found.append(last)
            elif fields[2].startswith("try="):
                last = dict(field.split("=", 1) for field in fields[2:] if "=" in field)
                last["gate"] = fields[1]
    return found


# The memory floor of the earlier attempts, 6.5e9 bytes in kB, before it was lowered for the judged runs.
EARLIER_MEM_MIN_KB = 6347657


def gate_lines(runs: list[Path]) -> list[str]:
    """The QUIET gate's enforced terms and each judged run's values, from the fields of its passing try lines."""
    tries = {path.name: _passing_tries(path / "quiet.txt") for path in runs}
    every = [entry for entries in tries.values() for entry in entries]
    for field in ("bound", "mem_min_kb", "allowed_timers"):
        values = sorted({entry.get(field, MISSING) for entry in every})
        if len(values) != 1 or values[0] == MISSING:
            raise TableError(f"the judged runs' passing QUIET lines name {len(values)} values of {field}")
    for field, want, _ in GATE_ZEROS:
        if any(entry.get(field) != want for entry in every):
            raise TableError(f"a judged run's passing QUIET line has {field} other than {want}")
    bound, floor, allowed = every[0]["bound"], every[0]["mem_min_kb"], every[0]["allowed_timers"]
    zeros = ", ".join(f"{want} {what}" for _, want, what in GATE_ZEROS)
    lines = [
        f"Each judged run's QUIET gate ran at its start and before each benchmark, after a settle; each gate passed "
        f"on the try shown, and its passing line records: {zeros}; {allowed} scheduled jobs allowed by name; load1 "
        f"below {bound}; available memory at least {floor} kB.",
        "",
        "| Run | Gate | Try | load1 | Available memory (kB) |",
        "|---|---|---|---|---|",
    ]
    below = sum(
        any(int(entry.get("mem_available_kb", EARLIER_MEM_MIN_KB)) < EARLIER_MEM_MIN_KB for entry in entries)
        for entries in tries.values()
    )
    earlier = f"the earlier attempts' bound of 6.5e9 bytes, {EARLIER_MEM_MIN_KB} kB"
    if below == 0:
        under = f"No judged run had a gate below {earlier}."
    else:
        runs_below = f"Each of the {below}" if below == len(tries) else f"{below} of the {len(tries)}"
        under = f"{runs_below} judged runs had a gate below {earlier}, and would have failed their first try under it."
    lines.insert(1, under)
    for name, entries in tries.items():
        lines += [
            f"| {name} | {entry['gate']} | {entry.get('try', MISSING)} | {entry.get('load1', MISSING)} "
            f"| {entry.get('mem_available_kb', MISSING)} |"
            for entry in entries
        ]
    return lines


def required_gates(precisions: list[str]) -> list[str]:
    """The gates a quieted run must have passed: its start, and one before each benchmark it publishes."""
    return ["start", *[f"bench_{precision}" for precision in precisions]]


def _is_decimal(text: str) -> bool:
    return re.fullmatch(r"\d+(\.\d+)?", text) is not None


def _breached_terms(path: Path) -> list[str]:
    """The gate terms a passing try line breaks by its own fields: load1 not below its bound, or available memory
    under its floor, where the line records them. The gate's PASS word is not taken on trust."""
    breached = set()
    for entry in _passing_tries(path):
        load, bound = entry.get("load1"), entry.get("bound")
        if load is not None and bound is not None and not (_is_decimal(load) and float(load) < float(bound)):
            breached.add("load1")
        memory, floor = entry.get("mem_available_kb"), entry.get("mem_min_kb")
        if memory is not None and floor is not None and not (memory.isdigit() and int(memory) >= int(floor)):
            breached.add("mem_available")
    return sorted(breached)


def _counts_allowed_timers(path: Path) -> bool:
    """Whether every try line carries ``allowed_timers=``; an earlier gate wrote the same line without that count."""
    tries = [line.split() for line in path.read_text().splitlines() if line.startswith("QUIET ") and "try=" in line]
    return all(any(field.startswith("allowed_timers=") for field in fields) for fields in tries)


def host_state(run_dir: Path | None, chosen: dict) -> str:
    """A run's host state, derived from data only.

    With a ``quiet.txt``, the run is quieted only when every gate in it ends in exactly one PASS and none in FAIL,
    and its passing lines pass the checks below.
    Without one, it is not quieted when every benchmark's load before timing is at or above the gate's bound;
    otherwise its state is not recorded.
    """
    precisions = measured(chosen)
    loads = [
        chosen[("benchmark", precision)]["results"]["cpu_load_1min_before_timing"]
        for precision in precisions
        if ("benchmark", precision) in chosen
    ]
    quiet = run_dir / "quiet.txt" if run_dir is not None else None
    if quiet is not None and quiet.is_file():
        gates = _quiet_gates(quiet)
        passed = bool(gates) and all(verdicts == ["PASS"] for verdicts in gates.values())
        state = "quieted, every QUIET gate passed" if passed else "not quieted, a QUIET gate did not pass"
        absent = [gate for gate in required_gates(precisions) if gate not in gates]
        breached = _breached_terms(quiet)
        # A PASS counts only with the try line just before it for the same gate.
        unpaired = sorted(set(gates) - {entry["gate"] for entry in _passing_tries(quiet)})
        if passed and absent:
            state = f"not quieted, no QUIET gate for {', '.join(absent)}"
        elif passed and unpaired:
            state = f"not quieted, a QUIET PASS has no try line for {', '.join(unpaired)}"
        elif passed and breached:
            state = f"not quieted, a passing QUIET line breaks its own {', '.join(breached)} term"
        passed = passed and not absent and not unpaired and not breached
        record = system_record(run_dir, precisions) if passed and is_recorded(run_dir) else None
        unsampled = [
            PRECISION_NAMES[precision] for precision in precisions if record is not None and precision not in record
        ]
        if unsampled:
            state = f"not quieted, no single sysmon file with samples for the {', '.join(unsampled)} benchmark job"
        elif record is not None and not _swap_clean(record, precisions):
            state = "not quieted, swap was in use or pages were swapped out during a benchmark job"
        elif not is_recorded(run_dir):
            state += ", recorded before the memory, swap and temperature reads"
        if not _counts_allowed_timers(quiet):
            state += " (its gate lines predate the count of allowed timers)"
    elif loads and all(load >= QUIET_LOAD_BOUND for load in loads):
        state = f"not quieted, load before every benchmark at or above the QUIET gate's {QUIET_LOAD_BOUND:.1f}"
    else:
        state = "host state not recorded"
    return f"{state}; one-minute CPU load before each main benchmark's timing {_range(loads, 2)}" if loads else state


def _range(values: list[float], digits: int) -> str:
    return f"{min(values):.{digits}f}-{max(values):.{digits}f}"


def _printed_share(part: float, whole: float) -> str:
    """``part`` as a percent of ``whole`` to one decimal, from the two values as printed to two decimals."""
    return f"{float(f'{part:.2f}') / float(f'{whole:.2f}') * 100:.1f}"


def _printed_spread(values: list[float], digits: int) -> str:
    """The spread as the difference of the printed endpoints, so a reader who subtracts gets the printed figure."""
    low, high = (float(f"{value:.{digits}f}") for value in (min(values), max(values)))
    return f"{high - low:.{digits}f}"


def _deviation(compare_logs, metric: str, precision: str, median: object, value: object) -> str:
    if not _is_plain_number(value):
        return "missing"
    if "points" in compare_logs.TOLERANCES.get(metric, {}):
        return f"{value:.2f} ({_signed(_shown(value) - _shown(median), 2)})"
    delta = compare_logs.judge(metric, precision, median, value)[0]
    return f"{value:.2f} ({_signed(float(delta.rstrip('%')), 1, '%') if delta.endswith('%') else delta})"


def _system_lines(runs: list[Path], precisions: list[str]) -> list[str]:
    """Per judged run and benchmark: swap at the job's start, swap-outs during it, lowest free memory, zone peaks."""
    rows = []
    for path in runs:
        record = system_record(path, precisions)
        for precision in precisions:
            entry = record.get(precision)
            if entry is None:
                rows.append(f"| {path.name} | {PRECISION_NAMES[precision]} | missing | missing | missing | missing |")
                continue
            peaks = ", ".join(f"{zone} {value:.1f}" for zone, value in entry["max_temp_c"].items())
            rows.append(
                f"| {path.name} | {PRECISION_NAMES[precision]} | {entry['swap_used_kb_at_start']} "
                f"| {entry['pswpout_delta']} | {entry['min_mem_available_mib']} | {peaks} |"
            )
    if not rows:
        return []
    starts = []
    for path in runs:
        sample = first_sample(path)
        if sample is None:
            continue
        zones = ", ".join(
            f"{key[: -len('_mc')]} {int(value) / 1000:.1f}"
            for key, value in sample.items()
            if key.endswith("_mc") and value.isdigit()
        )
        memory = sample.get("mem_available_kb", "")
        shown = f"{int(memory) // 1024} MiB" if memory.isdigit() else "NA"
        starts.append(
            f"- {path.name} first sample, {sample['utc']}: available memory {shown}, swap used "
            f"{sample.get('swap_used_kb', 'NA')} kB, temperatures (C) {zones}."
        )
    intervals = sampler_intervals(runs)
    if len(intervals) != 1:
        raise TableError(f"the judged runs' samplers name {len(intervals)} intervals: {', '.join(sorted(intervals))}")
    interval = intervals.pop()
    zones = sorted(
        {zone for path in runs for entry in system_record(path, precisions).values() for zone in entry["max_temp_c"]}
    )
    return [
        "",
        "Each judged run's state before any measurement, from the first sample of its first GPU job:",
        "",
        *starts,
        "",
        f"Memory, swap and temperature of each judged run's main benchmark jobs, sampled about every {interval} s, "
        f"with one more sample at the job's end, by "
        f"the host's sampler script, a separate process, over the whole job, warm-up included; runs shown apart had "
        f"no sampler. The thermal zones are the ones whose readings the records hold: {', '.join(zones)}.",
        "",
        "| Run | Precision | Swap used at start (kB) | Pages swapped out | Lowest available memory (MiB) "
        "| Highest temperature (C) |",
        "|---|---|---|---|---|---|",
        *rows,
        *ram_lines(runs),
    ]


def build_repeat_block(runs_dir: Path = RUNS_DIR, repeats_dir: Path | None = None) -> str:
    """The R-11 check among the judged runs, each against their median, with every other run shown apart."""
    import compare_logs  # compare_logs imports this module, so it is imported here, at use.

    repeats = _resolve_repeats(runs_dir, repeats_dir)
    runs, apart_runs = judged_and_apart(repeats) if repeats else ([], [])
    if not runs:
        return "No further runs are committed under `runs-repeat/`, so R-11 has not been checked."
    further = [chosen for _, chosen in judged_runs(repeats)]
    apart = [(path.name, select(load_logs(path))) for path in apart_runs]
    median = median_chosen(further)
    earlier = select_dir(runs_dir)
    apart.append(("earlier run", earlier))
    commits = sorted({log["commit"] for chosen in further for log in chosen.values()})
    earlier_commits = sorted({log["commit"][:7] for log in earlier.values()})
    names = [path.name for path in runs]
    also = (
        f" and runs {', '.join(path.name for path in apart_runs)} were quieted but recorded before the memory, swap "
        f"and temperature reads"
        if apart_runs
        else ""
    )
    lines = [
        f"R-11 checks that the {len(runs)} quieted runs {', '.join(names)} in `runs-repeat/`, at commit "
        f"{', '.join(f'`{commit[:7]}`' for commit in commits)}, agree with their median: a metric is IN when every "
        f"judged run is within its tolerance of the median, and OUT otherwise. Each run is part of the median it is "
        f"judged against, so this is the judged runs' consistency, not a re-measure from a fresh clone; "
        f"`scripts/compare_logs.py` checks a re-measure against the same median and tolerances. The tolerances are "
        f"the `PRD.md` values in `scripts/compare_logs.py`, unchanged. The spread comes from {len(runs)} runs on one "
        f"board, which is not a population. avg_power_w is the module's input power (tegrastats VDD_IN), which does "
        f"not include the carrier board's own loads. The earlier run in `runs/`, at "
        f"{', '.join(f'`{c}`' for c in earlier_commits)}, gave 0.1.0's table "
        f"without the quieting{also}; "
        f"{'they are' if apart_runs else 'it is'} shown apart with the deviation from the median, "
        f"an uncontrolled before-and-after difference that also takes in code and library changes, and not judged.",
        "",
        *gate_lines(runs),
        "",
        *[f"- {path.name}: {host_state(path, chosen)}." for path, chosen in zip(runs, further, strict=True)],
        *[f"- {path.name}: {host_state(path, chosen)}." for path, (_, chosen) in zip(apart_runs, apart, strict=False)],
        f"- earlier run (`runs/`): {host_state(None, earlier)}.",
        "",
        f"| Metric | Precision | Median | {' | '.join(names)} | Min-max | Spread | Tolerance | R-11 "
        f"| {' | '.join(name for name, _ in apart)} |",
        "|---|---|---|" + "---|" * len(names) + "---|---|---|---|" + "---|" * len(apart),
    ]
    missed = []
    for kind in compare_logs.KINDS:
        for precision in measured(median):
            base = median.get((kind, precision))
            if base is None:
                continue
            for metric, read in compare_logs.METRICS[kind]:
                if metric in compare_logs.REPORTED_ONLY:
                    continue
                value = read(base["results"])
                others = [
                    read(chosen[(kind, precision)]["results"]) if (kind, precision) in chosen else None
                    for chosen in further
                ]
                judged = [compare_logs.judge(metric, precision, value, other) for other in others]
                verdict = "OUT" if any(item[2] == "OUT" for item in judged) else "IN"
                if verdict == "OUT":
                    missed.append(f"{metric} {PRECISION_NAMES[precision]}")
                values = [other for other in others if other is not None]
                cells = " | ".join(f"{other:.2f}" if other is not None else "missing" for other in others)
                shown = " | ".join(
                    _deviation(
                        compare_logs,
                        metric,
                        precision,
                        value,
                        read(chosen[(kind, precision)]["results"]) if (kind, precision) in chosen else None,
                    )
                    for _, chosen in apart
                )
                lines.append(
                    f"| {metric} | {PRECISION_NAMES[precision]} | {value:.2f} | {cells} | {_range(values, 2)} "
                    f"| {_printed_spread(values, 2)} | {judged[0][1]} | {verdict} | {shown} |"
                )
    lines += [
        "",
        "Every quieted run lies within R-11's tolerance of the median above; the median is one of the three "
        "runs, so this reports how far they spread, not a pass."
        if not missed
        else "; ".join(f"R-11 not met for {name}" for name in missed) + ".",
    ]
    lines += _system_lines([path for path in runs if is_recorded(path)], measured(median))
    return "\n".join(lines)


BLOCKS = (
    ((BEGIN_MARKER, END_MARKER), lambda runs_dir, repeats_dir: build_block(runs_dir, repeats_dir)),
    (INT8_MARKERS, lambda runs_dir, repeats_dir: build_int8_block(runs_dir, repeats_dir)),
    (REPEAT_MARKERS, lambda runs_dir, repeats_dir: build_repeat_block(runs_dir, repeats_dir)),
    (DEPLOY_MARKERS, lambda runs_dir, repeats_dir: build_deploy_block(runs_dir, repeats_dir)),
    (SUMMARY_MARKERS, lambda runs_dir, repeats_dir: build_summary_block(runs_dir, repeats_dir)),
    (STAGES_MARKERS, lambda runs_dir, repeats_dir: build_stage_block(runs_dir, repeats_dir)),
)


def _between(text: str, markers: tuple[str, str]) -> tuple[str, str, str]:
    before, separator, rest = text.partition(markers[0])
    block, closing, after = rest.partition(markers[1])
    if not separator or not closing:
        raise ValueError(f"README has no {markers[0]} markers")
    return before, block, after


def readme_block(text: str, markers: tuple[str, str] = (BEGIN_MARKER, END_MARKER)) -> str:
    """Extract one current block from README text."""
    return _between(text, markers)[1].strip()


def readme_matches(text: str, runs_dir: Path = RUNS_DIR, repeats_dir: Path | None = None) -> bool:
    """Report whether every generated block whose markers the text carries is exactly what the logs make.

    The results markers are required; ``test_readme_table`` checks that the README carries every pair in ``BLOCKS``.
    """
    readme_block(text)
    return all(
        readme_block(text, markers) == make(runs_dir, repeats_dir) for markers, make in BLOCKS if markers[0] in text
    )


def write_readme(path: Path = README, runs_dir: Path = RUNS_DIR, repeats_dir: Path | None = None) -> None:
    """Replace everything between each pair of README markers with its generated block."""
    text = path.read_text()
    for markers, make in BLOCKS:
        before, _, after = _between(text, markers)
        text = f"{before}{markers[0]}\n{make(runs_dir, repeats_dir)}\n{markers[1]}{after}"
    path.write_text(text)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="update the README in place")
    parser.add_argument("--runs", type=Path, default=RUNS_DIR, help="directory of run logs (default: runs/)")
    parser.add_argument("--readme", type=Path, default=README, help="README to update with --write")
    args = parser.parse_args(argv)
    try:
        if args.write:
            write_readme(args.readme, args.runs)
        else:
            print("\n".join(f"{markers[0]}\n{make(args.runs, None)}\n{markers[1]}" for markers, make in BLOCKS))
    except TableError as error:
        print(f"generate_table: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
