# SPDX-License-Identifier: Apache-2.0
"""Benchmark statistics, tegrastats parsing and the result record, checked on CPU with known answers."""

import ast
import copy
import hashlib
import itertools
import os
import re
import resource
import subprocess
import time
import types
from pathlib import Path

import pytest
import torch
from PIL import Image

from peddet_orin import benchmark, runlog
from peddet_orin import preprocess as preprocess_module
from peddet_orin.model import load_detector
from peddet_orin.postprocess import Postprocessor
from strict_skips import checkout_skip_reason

# Samples 1, 2, 3, 4 and 10 ms: numpy's linear percentiles are 3.0, 7.6 and 9.76 ms, the mean is 4 ms.
SAMPLES_S = [0.001, 0.002, 0.003, 0.004, 0.010]
# tegrastats lines from two releases: GR3D_FREQ with and without the @[frequency] suffix.
TEGRASTATS_LINES = [
    "RAM 3000/7620MB (lfb 8x4MB) SWAP 0/3810MB CPU [5%@1510] GR3D_FREQ 40%@[624] VDD_IN 5000mW/5000mW\n",
    "RAM 3300/7620MB (lfb 8x4MB) SWAP 0/3810MB CPU [5%@1510] GR3D_FREQ 60% VDD_IN 7000mW/6000mW\n",
    "RAM 3100/7620MB (lfb 8x4MB) SWAP 0/3810MB CPU [5%@1510] GR3D_FREQ 80%@[624,624] VDD_IN 6000mW/6000mW\n",
]
BASELINE_LINES = [
    "RAM 2900/7620MB (lfb 8x4MB) GR3D_FREQ 0% VDD_IN 4000mW/4000mW\n",
    "RAM 3000/7620MB (lfb 8x4MB) GR3D_FREQ 10%@[305] VDD_IN 4000mW/4000mW\n",
]
RESULT_KEYS = {
    "runtime",
    "engine",
    "end_to_end",
    "repeats",
    "engine_p50_ms_per_repeat",
    "end_to_end_p50_ms_per_repeat",
    "peak_process_rss_mib",
    "system_ram_rise_mib",
    "avg_power_w",
    "power_samples",
    "power_mode",
    "cpu_load_1min_before_timing",
    "gpu_busy_pct_before_timing",
    "gpu_clock",
    "cpu_clocks",
    "stages",
    "postprocess_settings",
    "engine_sha256",
    "torch_num_threads",
    "annotations_sha256",
    "images_sha256",
    "pool_images",
}
SUMMARY_KEYS = {"p50_ms", "p90_ms", "p99_ms", "fps"}


def test_benchmark_summary_matches_hand_computed_values():
    summary = benchmark._summary(SAMPLES_S)
    assert summary == {
        "p50_ms": pytest.approx(3.0),
        "p90_ms": pytest.approx(7.6),
        "p99_ms": pytest.approx(9.76),
        "fps": pytest.approx(250.0),  # 1 / mean; the minimum would give 1000.
    }


def test_benchmark_power_is_mean_vdd_in_in_watts():
    assert benchmark.average_power_w(TEGRASTATS_LINES) == pytest.approx(6.0)
    assert benchmark.average_power_w([]) == runlog.UNREADABLE


def test_benchmark_gpu_busy_reads_both_gr3d_formats():
    assert benchmark.tegrastats_values(TEGRASTATS_LINES, benchmark.GPU_BUSY_PATTERN) == [40, 60, 80]
    assert benchmark.gpu_busy_pct(BASELINE_LINES) == pytest.approx(5.0)


def test_benchmark_ram_rise_is_timed_peak_minus_baseline_mean():
    # Peak 3300 MB while timing, baseline mean 2950 MB.
    assert benchmark.system_ram_rise_mib(TEGRASTATS_LINES, BASELINE_LINES) == pytest.approx(350.0)
    assert benchmark.system_ram_rise_mib([], BASELINE_LINES) == runlog.UNREADABLE


def test_benchmark_peak_rss_converts_kib_to_mib(monkeypatch):
    monkeypatch.setattr(resource, "getrusage", lambda who: types.SimpleNamespace(ru_maxrss=3 * 1024 * 1024))
    assert benchmark.peak_rss_mib() == pytest.approx(3072.0)


class FakeBackend:
    """Raw outputs that postprocess to no detections, shaped for SSDLite's anchors."""

    label = "fake-cpu"

    def __init__(self, detector) -> None:
        anchors = Postprocessor.from_torchvision(detector).anchors.shape[0]
        self.box_regression = torch.zeros(1, anchors, 4)
        self.class_logits = torch.zeros(1, anchors, 91)
        self.class_logits[..., 0] = 20.0  # Background everywhere.

    def __call__(self, batch):
        return self.box_regression, self.class_logits


GPU_FILES = ("GPU_GOVERNOR_FILE", "GPU_CUR_FREQ_FILE", "GPU_MIN_FREQ_FILE", "GPU_MAX_FREQ_FILE")


def fake_clocks(tmp_path, gpu=(None, None, None, None), cpus=None) -> dict:
    """Stand-in sysfs files under tmp_path; None leaves a file missing. Returns the names to patch."""
    root = tmp_path / "clocks"
    root.mkdir(exist_ok=True)
    patched = {}
    for name, value in zip(GPU_FILES, gpu, strict=True):
        path = root / name.lower()
        if value is not None:
            path.write_text(f"{value}\n")
        patched[name] = str(path)
    policies = []
    for policy, values in (cpus or {}).items():
        files = []
        for kind, value in zip(("governor", "cur", "max"), values, strict=True):
            path = root / f"{policy}_{kind}"
            if value is not None:
                path.write_text(f"{value}\n")
            files.append(str(path))
        policies.append((policy, *files))
    patched["CPU_POLICIES"] = tuple(policies)
    return patched


def _patch(monkeypatch, patched):
    for name, value in patched.items():
        monkeypatch.setattr(benchmark, name, value)


BOARD = {
    "gpu": ("performance", 1020000000, 306000000, 1020000000),
    "cpus": {"policy0": ("schedutil", 1728000, 1728000), "policy4": ("schedutil", 729600, 1728000)},
}


def test_clock_records_count_samples_at_max_per_clock(tmp_path, monkeypatch):
    _patch(monkeypatch, fake_clocks(tmp_path, BOARD["gpu"], BOARD["cpus"]))
    sampler = benchmark.ClockSampler(benchmark.clock_files())
    sampler.read_once()
    Path(benchmark.GPU_CUR_FREQ_FILE).write_text("624000000\n")
    sampler.read_once()
    gpu, cpus = benchmark.clock_records(sampler)
    assert gpu == {
        "governor": "performance",
        "max_hz": 1020000000,
        "min_hz": 306000000,
        "cur_hz_counts": {"1020000000": 1, "624000000": 1},
        "samples": 2,
        "unreadable_samples": 0,
        "at_max_samples": 1,
    }
    assert cpus["policy0"]["at_max_samples"] == 2 and cpus["policy0"]["max_khz"] == 1728000
    assert cpus["policy4"]["at_max_samples"] == 0 and cpus["policy4"]["cur_khz_counts"] == {"729600": 2}
    assert runlog.RESULT_CHECKS["benchmark"]["gpu_clock"](gpu)
    assert runlog.RESULT_CHECKS["benchmark"]["cpu_clocks"](cpus)


def test_clock_records_missing_files_are_unreadable(tmp_path, monkeypatch):
    _patch(monkeypatch, fake_clocks(tmp_path, cpus={"policy0": (None, None, None)}))
    sampler = benchmark.ClockSampler(benchmark.clock_files())
    sampler.start()
    sampler.stop()
    gpu, cpus = benchmark.clock_records(sampler)
    for record, unit in ((gpu, "hz"), (cpus["policy0"], "khz")):
        assert record["governor"] == record[f"max_{unit}"] == runlog.UNREADABLE
        assert record[f"cur_{unit}_counts"] == {} and record["unreadable_samples"] == record["samples"] >= 1
        assert record["at_max_samples"] == runlog.UNREADABLE
    assert runlog.RESULT_CHECKS["benchmark"]["gpu_clock"](gpu)
    assert runlog.RESULT_CHECKS["benchmark"]["cpu_clocks"](cpus)


def test_clock_reader_process_samples_every_file_until_stopped(tmp_path, monkeypatch):
    """The reader runs in its own process and keeps sampling while the caller only waits."""
    _patch(monkeypatch, fake_clocks(tmp_path, BOARD["gpu"], BOARD["cpus"]))
    monkeypatch.setattr(benchmark, "TEGRASTATS_INTERVAL_MS", 20)
    sampler = benchmark.ClockSampler(benchmark.clock_files())
    sampler.start()
    assert sampler.process is not None and sampler.process.pid != os.getpid()
    time.sleep(1.0)
    sampler.stop()
    assert len(sampler.samples) == 3 and all(len(samples) >= 5 for samples in sampler.samples)
    assert set(sampler.samples[0]) == {1020000000} and set(sampler.samples[2]) == {729600}
    assert sampler.unreadable == [0, 0, 0]


def test_clock_reader_lines_are_parsed_and_short_lines_dropped():
    sampler = benchmark.ClockSampler(["a", "b"])
    sampler.add_lines(["1020000000 1728000", "UNREADABLE 1728000", "624000000", ""])
    assert sampler.samples == [[1020000000], [1728000, 1728000]] and sampler.unreadable == [1, 0]


def test_clock_paths_are_the_ten_sysfs_files():
    """The source names exactly these ten absolute paths, and no other form of them."""
    assert benchmark.GPU_GOVERNOR_FILE == "/sys/class/devfreq/17000000.gpu/governor"
    assert benchmark.GPU_CUR_FREQ_FILE == "/sys/class/devfreq/17000000.gpu/cur_freq"
    assert benchmark.GPU_MIN_FREQ_FILE == "/sys/class/devfreq/17000000.gpu/min_freq"
    assert benchmark.GPU_MAX_FREQ_FILE == "/sys/class/devfreq/17000000.gpu/max_freq"
    assert benchmark.CPU_POLICIES == (
        (
            "policy0",
            "/sys/devices/system/cpu/cpufreq/policy0/scaling_governor",
            "/sys/devices/system/cpu/cpufreq/policy0/scaling_cur_freq",
            "/sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq",
        ),
        (
            "policy4",
            "/sys/devices/system/cpu/cpufreq/policy4/scaling_governor",
            "/sys/devices/system/cpu/cpufreq/policy4/scaling_cur_freq",
            "/sys/devices/system/cpu/cpufreq/policy4/scaling_max_freq",
        ),
    )


REAL_TEGRASTATS = benchmark.TegrastatsSampler


class FakeTegrastats(REAL_TEGRASTATS):
    """Three tegrastats readings at 5 W, without a process."""

    def start(self) -> None:
        self.lines += ["RAM 1000/7620MB GR3D_FREQ 0% VDD_IN 5000mW/5000mW\n"] * 3

    def stop(self) -> None:
        pass


@pytest.fixture
def cpu_benchmark(tmp_path, monkeypatch):
    """Run benchmark.main on CPU with tiny images, no tegrastats and no log file; return the results."""
    images = tmp_path / "val2017"
    images.mkdir()
    for number in range(3):
        Image.new("RGB", (40 + number, 30)).save(images / f"{number:012d}.jpg")
    # The real pool is 200 images; these runs time the 3 tiny ones.
    monkeypatch.setattr(benchmark, "IMAGE_POOL_SIZE", 3)
    written = {}

    def capture(self):
        written["record"] = self
        return tmp_path / "log.json"

    monkeypatch.setattr(runlog.RunLog, "_write", capture)
    monkeypatch.setattr(runlog, "other_gpu_process_count", lambda: 0)
    monkeypatch.setattr(runlog, "command_output", lambda arguments: "MODE TEST")
    monkeypatch.setattr(benchmark, "TEGRASTATS", "peddet-orin-absent-tegrastats")
    monkeypatch.setattr(benchmark, "TegrastatsSampler", FakeTegrastats)
    monkeypatch.setattr(benchmark, "BASELINE_SAMPLE_S", 0.0)
    # Never read the host's own devfreq node in a test: point all four files into tmp_path.
    _patch(monkeypatch, fake_clocks(tmp_path, BOARD["gpu"], BOARD["cpus"]))
    monkeypatch.setattr(benchmark, "load_detector", lambda pretrained: load_detector(pretrained=False))
    monkeypatch.setattr(
        benchmark, "load_backend", lambda prog, precision, device, detector, engine: FakeBackend(detector)
    )

    def run(*extra: str) -> dict:
        arguments = ["--precision", "fp32", "--device", "cpu", "--data-dir", str(tmp_path)]
        assert benchmark.main([*arguments, "--warmup", "1", "--iterations", "2", "--repeats", "2", *extra]) == 0
        return written["record"].results

    return run


def test_benchmark_result_record_has_the_schema_keys(cpu_benchmark):
    results = cpu_benchmark()
    assert set(results) == RESULT_KEYS
    assert set(results["engine"]) == SUMMARY_KEYS
    assert set(results["end_to_end"]) == SUMMARY_KEYS
    assert results["repeats"] == 2
    for key in ("engine_p50_ms_per_repeat", "end_to_end_p50_ms_per_repeat"):
        assert len(results[key]) == 2
        assert all(isinstance(value, float) for value in results[key])
    assert results["runtime"] == "fake-cpu"
    assert results["pool_images"] == 3
    clock = results["gpu_clock"]
    assert clock["governor"] == "performance" and (clock["min_hz"], clock["max_hz"]) == (306000000, 1020000000)
    assert clock["at_max_samples"] == clock["samples"] >= 1 and clock["unreadable_samples"] == 0
    assert set(results["cpu_clocks"]) == {"policy0", "policy4"}
    assert results["cpu_clocks"]["policy4"]["at_max_samples"] == 0
    assert isinstance(results["cpu_load_1min_before_timing"], float)
    assert isinstance(results["peak_process_rss_mib"], float)
    assert results["power_samples"] >= 3
    assert results["avg_power_w"] == 5.0
    assert results["power_mode"] == "MODE TEST"


def test_benchmark_pools_repeats_and_reads_load_and_power_mode_before_timing(cpu_benchmark, monkeypatch):
    events = []
    # One warm-up at 100 ms, then four timed iterations at 1, 2, 3 and 4 ms (end-to-end twice that).
    durations = itertools.chain([0.1], [0.001, 0.002, 0.003, 0.004])

    def fake_iteration(backend, postprocess, encoded):
        events.append("iteration")
        seconds = next(durations)
        return benchmark.IterationTimes(0.5 * seconds, 0.25 * seconds, seconds, 0.25 * seconds, 2 * seconds)

    def fake_load():
        events.append("load")
        return (1.25, 1.0, 1.0)

    monkeypatch.setattr(benchmark, "_iteration", fake_iteration)

    def fake_power_mode(arguments):
        events.append("power_mode")
        return "MODE TEST"

    monkeypatch.setattr(benchmark.os, "getloadavg", fake_load)
    monkeypatch.setattr(runlog, "command_output", fake_power_mode)
    results = cpu_benchmark()
    assert results["engine"]["p50_ms"] == pytest.approx(2.5)
    assert results["engine"]["fps"] == pytest.approx(400.0)
    assert results["end_to_end"]["p99_ms"] == pytest.approx(2 * (3 + 0.97))
    assert results["engine_p50_ms_per_repeat"] == [pytest.approx(1.5), pytest.approx(3.5)]
    assert results["end_to_end_p50_ms_per_repeat"] == [pytest.approx(3.0), pytest.approx(7.0)]
    # The load average and the power mode are both read after warm-up and before the first timed iteration.
    assert events == ["iteration", "load", "power_mode", "iteration", "iteration", "iteration", "iteration"]
    assert results["cpu_load_1min_before_timing"] == 1.25
    # Each stage is summarised over all four timed iterations; the engine stage is the engine summary itself.
    stages = results["stages"]
    assert list(stages) == ["decode", "preprocess", "engine", "postprocess"]
    assert stages["engine"] == results["engine"]
    assert stages["decode"]["p50_ms"] == pytest.approx(1.25)
    assert stages["preprocess"]["p50_ms"] == stages["postprocess"]["p50_ms"] == pytest.approx(0.625)
    assert stages["postprocess"]["fps"] == pytest.approx(1600.0)


def test_each_stage_is_timed_between_its_own_perf_counter_readings(monkeypatch):
    """Five readings bound the four stages; engine and end-to-end are computed as before."""
    readings = iter([10.0, 11.0, 13.0, 16.0, 20.0])
    monkeypatch.setattr(benchmark, "time", types.SimpleNamespace(perf_counter=lambda: next(readings)))
    calls = []
    monkeypatch.setattr(benchmark, "_decode", lambda encoded: calls.append("decode") or torch.zeros(3, 4, 5))
    monkeypatch.setattr(benchmark, "preprocess", lambda image, **options: calls.append("preprocess") or image)

    def backend(batch):
        calls.append("engine")
        return "boxes", "logits"

    times = benchmark._iteration(backend, lambda *outputs: calls.append("postprocess"), b"jpeg")
    assert calls == ["decode", "preprocess", "engine", "postprocess"]
    assert times == benchmark.IterationTimes(1.0, 2.0, 3.0, 4.0, 10.0)
    assert times.decode + times.preprocess + times.engine + times.postprocess == times.end_to_end


def test_benchmark_records_stage_summaries_and_postprocess_settings(cpu_benchmark):
    results = cpu_benchmark()
    assert set(results["stages"]) == set(runlog.BENCHMARK_STAGES)
    assert all(set(summary) == SUMMARY_KEYS for summary in results["stages"].values())
    detector = load_detector(pretrained=False)
    assert results["postprocess_settings"] == {
        "score_threshold": detector.score_thresh,
        "nms_iou_threshold": detector.nms_thresh,
        "top_k_per_class": detector.topk_candidates,
        "detections_per_image": detector.detections_per_img,
        "num_classes": 91,
    }
    for key in ("stages", "postprocess_settings"):
        assert runlog.OPTIONAL_CHECKS["benchmark"][key](results[key])


def test_benchmark_logs_the_engine_hash_for_tensorrt_and_none_for_fp32(cpu_benchmark, tmp_path):
    assert cpu_benchmark()["engine_sha256"] == "-"
    engine = tmp_path / "fp16.engine"
    engine.write_bytes(b"fp16 engine")
    results = cpu_benchmark("--precision", "fp16", "--engine", str(engine))
    assert results["engine_sha256"] == hashlib.sha256(b"fp16 engine").hexdigest()
    results = cpu_benchmark("--precision", "fp32-trt", "--engine", str(engine))
    assert results["engine_sha256"] == hashlib.sha256(b"fp16 engine").hexdigest()


def test_benchmark_logs_torchs_cpu_thread_count(cpu_benchmark, monkeypatch):
    monkeypatch.setattr(benchmark.torch, "get_num_threads", lambda: 3)
    assert cpu_benchmark()["torch_num_threads"] == 3


def test_the_full_image_check_runs_once_per_pooled_image_and_never_while_timing(cpu_benchmark, monkeypatch):
    """Three pooled images, one warm-up and four timed iterations: the range check runs three times."""
    checked = []
    full_check = preprocess_module.check_pixel_range

    def counting_check(image):
        checked.append(image)
        full_check(image)

    monkeypatch.setattr(preprocess_module, "check_pixel_range", counting_check)
    iterations = []
    real_iteration = benchmark._iteration

    def counting_iteration(*arguments):
        iterations.append(len(checked))
        return real_iteration(*arguments)

    monkeypatch.setattr(benchmark, "_iteration", counting_iteration)
    cpu_benchmark()
    assert len(checked) == 3
    assert iterations == [3] * 5


def test_the_timed_iteration_checks_only_the_layout(tmp_path, monkeypatch):
    def refuse(image):
        raise AssertionError("the full-frame range check ran inside the timed iteration")

    monkeypatch.setattr(preprocess_module, "check_image", refuse)
    monkeypatch.setattr(preprocess_module, "check_pixel_range", refuse)
    detector = load_detector(pretrained=False)
    Image.new("RGB", (40, 30)).save(tmp_path / "image.jpg")
    encoded = (tmp_path / "image.jpg").read_bytes()
    times = benchmark._iteration(FakeBackend(detector), Postprocessor.from_torchvision(detector), encoded)
    assert times.end_to_end > 0
    monkeypatch.setattr(benchmark, "_decode", lambda encoded: torch.zeros(30, 40, 3))
    with pytest.raises(ValueError, match="3 channels first"):
        benchmark._iteration(FakeBackend(detector), Postprocessor.from_torchvision(detector), encoded)


def test_a_pooled_image_out_of_range_is_named(monkeypatch):
    monkeypatch.setattr(benchmark, "_decode", lambda encoded: torch.full((3, 4, 5), float(len(encoded))))
    benchmark.check_pool([b"x"])
    with pytest.raises(ValueError, match=r"pooled image 1: expected values in \[0, 1\], got values from 2 to 2"):
        benchmark.check_pool([b"x", b"xy"])


def test_the_deploy_postprocess_writes_its_own_log_kind(cpu_benchmark, monkeypatch):
    written = []
    capture = runlog.RunLog._write

    def recording(self):
        written.append(self)
        return capture(self)

    monkeypatch.setattr(runlog.RunLog, "_write", recording)
    results = cpu_benchmark("--postprocess", "deploy")
    assert written[0].kind == "benchmark_deploy" and set(results) == RESULT_KEYS
    assert results["postprocess_settings"]["kept_labels"] == [1]
    assert results["postprocess_settings"]["score_threshold"] == 0.5
    assert runlog.RESULT_CHECKS["benchmark_deploy"]["postprocess_settings"](results["postprocess_settings"])
    cpu_benchmark()
    assert written[1].kind == "benchmark" and "kept_labels" not in written[1].results["postprocess_settings"]
    assert benchmark.build_parser().parse_args(["--precision", "fp16"]).postprocess == "standard"


def test_the_standard_run_prints_its_old_line_and_the_deploy_run_names_itself(cpu_benchmark, capsys):
    cpu_benchmark()
    assert re.search(r"^fp32: end-to-end p50 \d+\.\d\d ms$", capsys.readouterr().out, re.M)
    cpu_benchmark("--postprocess", "deploy")
    assert re.search(r"^fp32 deploy: end-to-end p50 \d+\.\d\d ms$", capsys.readouterr().out, re.M)


def test_a_benchmark_without_power_samples_stops_with_one_line_and_writes_no_log(cpu_benchmark, monkeypatch, capsys):
    monkeypatch.setattr(benchmark, "TegrastatsSampler", REAL_TEGRASTATS)
    with pytest.raises(SystemExit) as stopped:
        cpu_benchmark()
    assert stopped.value.code == 2
    assert "gave no power samples; no log written" in capsys.readouterr().err


def test_a_timed_iteration_that_raises_still_stops_the_samplers_and_closes_the_backend(cpu_benchmark, monkeypatch):
    """Released in reverse order of acquisition: clock reader, tegrastats sampler, backend; and no log is written."""
    events = []

    class RecordingTegrastats(FakeTegrastats):
        def start(self) -> None:
            events.append("tegrastats start")
            super().start()

        def stop(self) -> None:
            events.append("tegrastats stop")

    real_clock = benchmark.ClockSampler

    class RecordingClock(real_clock):
        def start(self) -> None:
            events.append("clock start")
            super().start()

        def stop(self) -> None:
            events.append("clock stop")
            super().stop()

    class ClosingBackend(FakeBackend):
        def close(self) -> None:
            events.append("backend close")

    monkeypatch.setattr(benchmark, "TegrastatsSampler", RecordingTegrastats)
    monkeypatch.setattr(benchmark, "ClockSampler", RecordingClock)
    monkeypatch.setattr(
        benchmark, "load_backend", lambda prog, precision, device, detector, engine: ClosingBackend(detector)
    )
    written = []
    monkeypatch.setattr(runlog.RunLog, "_write", lambda self: written.append(self))
    real_iteration = benchmark._iteration
    calls = []

    def failing_iteration(*arguments):
        calls.append(1)
        if len(calls) == 3:  # One warm-up, then the second timed iteration raises.
            raise RuntimeError("timed iteration failed")
        return real_iteration(*arguments)

    monkeypatch.setattr(benchmark, "_iteration", failing_iteration)
    with pytest.raises(RuntimeError, match="timed iteration failed"):
        cpu_benchmark()
    assert events == [
        "tegrastats start",
        "tegrastats stop",
        "tegrastats start",
        "clock start",
        "clock stop",
        "tegrastats stop",
        "backend close",
    ]
    assert written == []


def test_the_benchmark_hashes_its_annotations_and_the_names_of_the_images_it_times(tmp_path):
    images = tmp_path / "val2017"
    images.mkdir()
    for name in ("000000000002.jpg", "000000000001.jpg"):
        (images / name).write_bytes(b"jpeg")
    annotations = tmp_path / "instances_val2017.json"
    annotations.write_bytes(b"{}")
    hashes = benchmark.input_hashes(annotations, images)
    assert hashes["annotations_sha256"] == hashlib.sha256(b"{}").hexdigest()
    assert hashes["images_sha256"] == hashlib.sha256(b"000000000001.jpg\n000000000002.jpg\n").hexdigest()
    assert benchmark.input_hashes(tmp_path / "absent.json", images)["annotations_sha256"] == runlog.UNREADABLE


def test_the_benchmark_keeps_every_timed_iteration_and_power_reading_for_its_raw_file():
    times = [
        benchmark.IterationTimes(0.001, 0.002, 0.003, 0.004, 0.010),
        benchmark.IterationTimes(0.0011, 0, 0, 0, 0.02),
    ]
    raw = benchmark.raw_record([times[:1], times[1:]], [5000, 5100])
    assert raw["columns"] == ["decode", "preprocess", "engine", "postprocess", "end_to_end"]
    assert raw["repeats"] == [[[1.0, 2.0, 3.0, 4.0, 10.0]], [[1.1, 0.0, 0.0, 0.0, 20.0]]]
    assert raw["vdd_in_mw"] == [5000, 5100] and raw["unit"] == "ms" and raw["decimals"] == 4


class _StuckChild:
    """A sampler child that ignores the first terminate: its first bounded wait times out."""

    def __init__(self, waits_that_time_out=1):
        self.calls, self.left = [], waits_that_time_out

    def terminate(self):
        self.calls.append("terminate")

    def kill(self):
        self.calls.append("kill")

    def wait(self, timeout=None):
        self.calls.append(("wait", timeout))
        if self.left:
            self.left -= 1
            raise benchmark.subprocess.TimeoutExpired("sampler", timeout)
        return 0


def test_a_sampler_child_that_ignores_terminate_is_killed_and_stop_returns():
    child = _StuckChild()
    benchmark.end_sampler(child)
    bound = benchmark.SAMPLER_STOP_TIMEOUT_S
    assert child.calls == ["terminate", ("wait", bound), "kill", ("wait", bound)]


def test_a_sampler_child_that_outlives_its_kill_still_lets_stop_return():
    child = _StuckChild(waits_that_time_out=2)
    benchmark.end_sampler(child)
    assert child.calls[-2:] == ["kill", ("wait", benchmark.SAMPLER_STOP_TIMEOUT_S)]


def test_both_samplers_stop_through_the_bounded_end(monkeypatch):
    ended = []
    monkeypatch.setattr(benchmark, "end_sampler", lambda process: ended.append(process))
    tegrastats = benchmark.TegrastatsSampler()
    tegrastats.process, tegrastats.thread = "tegrastats-child", benchmark.threading.Thread(target=lambda: None)
    tegrastats.thread.start()
    tegrastats.stop()
    clock = benchmark.ClockSampler(["a"])
    clock.process = "clock-child"
    clock.read_once = lambda: None
    clock.stop()
    assert ended == ["tegrastats-child", "clock-child"]


class StuckTegrastats(FakeTegrastats):
    """Readings as FakeTegrastats gives them, but its process outlives its kill."""

    def stop(self) -> None:
        self.stuck = True


def test_a_sampler_that_does_not_stop_stops_the_benchmark_and_writes_no_log(cpu_benchmark, monkeypatch, capsys):
    monkeypatch.setattr(benchmark, "TegrastatsSampler", StuckTegrastats)
    writes = []
    monkeypatch.setattr(runlog.RunLog, "_write", lambda self: writes.append(self))
    with pytest.raises(SystemExit) as stopped:
        cpu_benchmark()
    assert stopped.value.code == 2 and writes == []
    assert "a sampler process did not stop; no log written" in capsys.readouterr().err


def test_end_sampler_reports_whether_the_child_exited():
    assert benchmark.end_sampler(_StuckChild()) is True
    assert benchmark.end_sampler(_StuckChild(waits_that_time_out=2)) is False


# The sha256 of the timed loop in benchmark.main, of _iteration and of evaluate.person_ap and detect_people, each as
# ast.dump of its arguments and body with the docstring left out: the same at 8427133, where the judged runs were
# measured, at 0.1.1 (5a7847f) and in this release, on Python 3.11 and 3.12. A change to what is timed or scored
# fails here, so "outside the timed loop" and "the scoring is unchanged" are checked, not only stated.
MEASURED_CODE_SHA256 = {
    "benchmark.main timed loop": "aeccfe5337bdd4e3a10846fc011eee802b383b1f9efe1ef6710fc882cfd1b999",
    "benchmark._iteration": "9fa6609d48cc523e7944b03be286d3862c8218b6a97be84867c5811b01bf182a",
    "evaluate.person_ap": "71f1e298fea2b6320b7f84781e4b65734824c58bee18012422ea9abdbf938bf8",
    "evaluate.detect_people": "cb07d836dada60d8deea78ff2676ef493df3cc368b5c78df266ffff532663272",
}
# The judged runs' commit. It is the parent of the 0.1.1 release commit, so a clone of the public history holds it.
REPO_ROOT = Path(__file__).resolve().parents[1]
JUDGED_COMMIT = "84271330d28b3fb779ea495de9b711759c9f51ba"
# The code the timed loop and the scoring reach, compared whole with the same files at JUDGED_COMMIT: every module
# that _iteration and detect_people call into, and the names they use from benchmark, export and evaluate.
REACHED_MODULES = ("preprocess.py", "postprocess.py", "backends.py", "cuda_native.py", "model.py", "debug.py", "cli.py")
REACHED_NAMES = {
    "benchmark.py": ("_decode", "IterationTimes", "_iteration"),
    "evaluate.py": ("person_ap", "detect_people"),
    "export.py": ("INPUT_NAME", "OUTPUT_NAMES"),
}
HISTORY_SKIP = checkout_skip_reason(REPO_ROOT, history=True)
needs_history = pytest.mark.skipif(HISTORY_SKIP is not None, reason=HISTORY_SKIP or "")


def _without_docstring(body):
    first = body[0] if body else None
    is_doc = isinstance(first, ast.Expr) and isinstance(getattr(first, "value", None), ast.Constant)
    return body[1:] if is_doc and isinstance(first.value.value, str) else body


def _digest(nodes):
    text = "\n".join(ast.dump(node, annotate_fields=True, include_attributes=False) for node in nodes)
    return hashlib.sha256(text.encode()).hexdigest()


def _function(tree, name):
    return next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == name)


def measured_code_sha256(read) -> dict[str, str]:
    """The MEASURED_CODE_SHA256 digests of the sources ``read(file name)`` returns."""
    bench = ast.parse(read("benchmark.py"))
    scoring = ast.parse(read("evaluate.py"))
    loop = next(
        node
        for node in ast.walk(_function(bench, "main"))
        if isinstance(node, ast.For) and isinstance(node.target, ast.Name) and node.target.id == "repeat_picks"
    )
    found = {"benchmark.main timed loop": _digest([loop])}
    for key, tree, name in (
        ("benchmark._iteration", bench, "_iteration"),
        ("evaluate.person_ap", scoring, "person_ap"),
        ("evaluate.detect_people", scoring, "detect_people"),
    ):
        node = _function(tree, name)
        found[key] = _digest([node.args, *_without_docstring(node.body)])
    return found


def reached_code(read) -> dict[str, str]:
    """ast.dump of the reached code, docstrings left out at every level, keyed by module and top-level name."""

    def stripped(node):
        node = copy.deepcopy(node)
        for inner in ast.walk(node):
            if isinstance(inner, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                inner.body = _without_docstring(inner.body) or [ast.Pass()]
        return ast.dump(node, annotate_fields=True, include_attributes=False)

    def top_name(node):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return node.name
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            return ",".join(ast.unparse(target) for target in targets)
        return None

    code = {}
    for module in REACHED_MODULES:
        code[module] = stripped(ast.parse(read(module)))
    for module, names in REACHED_NAMES.items():
        tree = ast.parse(read(module))
        for name in names:
            nodes = [node for node in tree.body if top_name(node) == name]
            assert len(nodes) == 1, (module, name)
            code[f"{module}:{name}"] = stripped(nodes[0])
    return code


def _read_tree(name: str) -> str:
    return (Path(benchmark.__file__).resolve().parent / name).read_text()


def _read_judged(name: str) -> str:
    done = subprocess.run(
        ["git", "show", f"{JUDGED_COMMIT}:src/peddet_orin/{name}"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout


def test_the_timed_loop_and_the_scoring_are_the_judged_runs_code():
    assert measured_code_sha256(_read_tree) == MEASURED_CODE_SHA256


@needs_history
def test_the_pinned_digests_are_those_of_the_judged_commit():
    assert measured_code_sha256(_read_judged) == MEASURED_CODE_SHA256


@needs_history
def test_the_code_the_timed_loop_and_the_scoring_reach_is_the_judged_runs_code():
    judged, now = reached_code(_read_judged), reached_code(_read_tree)
    assert sorted(judged) == sorted(now)
    assert [key for key in now if now[key] != judged[key]] == []
