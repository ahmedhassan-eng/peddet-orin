# SPDX-License-Identifier: Apache-2.0
"""The README results block must be exactly what the logs generate."""

import hashlib
import json
import re
import shutil

import pytest

import compare_logs
import generate_table
from test_run_logs import make_log

NUMERIC_CELL = re.compile(r"^\d+\.\d+$")


def test_readme_table_equals_generated_table():
    assert generate_table.readme_matches(generate_table.README.read_text())


def test_the_readme_carries_every_generated_block():
    text = generate_table.README.read_text()
    for markers, _ in generate_table.BLOCKS:
        assert text.count(markers[0]) == 1 and text.count(markers[1]) == 1, markers


def test_editing_one_number_is_detected(tmp_path):
    # Synthetic logs, so the test does not depend on the committed numbers.
    for index, log in enumerate([make_log("eval", "fp16"), make_log("benchmark", "fp16")]):
        (tmp_path / f"{index}.json").write_text(json.dumps(log))
    block = generate_table.build_block(tmp_path)
    text = f"intro\n{generate_table.BEGIN_MARKER}\n{block}\n{generate_table.END_MARKER}\nend\n"
    assert generate_table.readme_matches(text, tmp_path)
    lines = block.splitlines()
    row = next(index for index, line in enumerate(lines) if line.startswith("| GPU, TensorRT FP16"))
    numeric = [index for index, cell in enumerate(lines[row].split(" | ")) if NUMERIC_CELL.match(cell)]
    assert len(numeric) >= 5
    # Every numeric cell of the row, one at a time: a hand edit to any column is caught, not only the first.
    for column in numeric:
        cells = lines[row].split(" | ")
        original = cells[column]
        cells[column] = original[:-1] + ("1" if original[-1] != "1" else "2")
        edited = "\n".join([*lines[:row], " | ".join(cells), *lines[row + 1 :]])
        assert NUMERIC_CELL.match(cells[column]) and cells[column] != original
        assert not generate_table.readme_matches(text.replace(block, edited), tmp_path), column


QUIET_PASSED = "".join(
    f"QUIET {gate} try=1 held_active=0 allowed_timers=3 scopes_over=0 busy_services=0 load1=0.80 bound=1.0 "
    "swap_used_kb=0 pswpout_delta=0 mem_available_kb=6000000 mem_min_kb=5859375 fail=none 2026-01-01T00:00:00Z\n"
    f"QUIET {gate} PASS\n"
    for gate in ("start", "bench_fp32", "bench_fp16", "bench_int8")
)


def _copy_runs(source, destination, scale_power=1.0):
    destination.mkdir(parents=True)
    for path in source.glob("*.json"):
        log = json.loads(path.read_text())
        if log["kind"] == "benchmark" and isinstance(log["results"]["avg_power_w"], float):
            log["results"]["avg_power_w"] *= scale_power
        (destination / path.name).write_text(json.dumps(log))


def test_the_repeat_block_judges_every_further_run_against_the_prd_tolerances(tmp_path):
    for name in ("run1", "run2", "run3"):
        _copy_runs(generate_table.RUNS_DIR, tmp_path / name)
    for name in ("run1", "run2", "run3"):
        (tmp_path / name / "quiet.txt").write_text(QUIET_PASSED)
    block = generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)
    assert "R-11 checks that the 3 quieted runs" in block and "| OUT |" not in block
    assert "3 runs on one board, which is not a population" in block
    assert "- earlier run (`runs/`): not quieted, load before every benchmark at or above" in block
    assert "- run1: quieted, every QUIET gate passed, recorded before the memory, swap and temperature reads;" in block
    assert "not quieted" not in block.split("- earlier run")[0]
    assert block.endswith("so this reports how far they spread, not a pass.")


def test_deleting_one_pass_stops_the_generator(tmp_path):
    _copy_runs(generate_table.RUNS_DIR, tmp_path / "run1")
    quiet = tmp_path / "run1" / "quiet.txt"
    quiet.write_text(QUIET_PASSED)
    assert "- run1: quieted," in generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)
    quiet.write_text(QUIET_PASSED.replace("QUIET bench_fp16 PASS\n", ""))
    for build in (generate_table.build_repeat_block, generate_table.build_block, generate_table.build_int8_block):
        with pytest.raises(generate_table.TableError, match="run run1 is not quieted .not quieted, a QUIET gate did"):
            build(generate_table.RUNS_DIR, tmp_path)


def test_a_judged_run_without_a_quiet_file_stops_the_generator(tmp_path):
    for name in ("run1", "run2"):
        _copy_runs(generate_table.RUNS_DIR, tmp_path / name)
    (tmp_path / "run1" / "quiet.txt").write_text(QUIET_PASSED)
    with pytest.raises(generate_table.TableError, match="judged run run2 is not quieted"):
        generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)


# The earlier gate wrote no count of allowed timers and no swap or memory fields.
QUIET_EARLIER = re.sub(
    r" allowed_timers=3| swap_used_kb=0 pswpout_delta=0 mem_available_kb=\d+ mem_min_kb=\d+ fail=none", "", QUIET_PASSED
)


def test_both_quiet_line_forms_are_read_and_the_earlier_one_is_noted(tmp_path):
    for name in ("run1", "run2", "run3"):
        _copy_runs(generate_table.RUNS_DIR, tmp_path / name)
    (tmp_path / "run1" / "quiet.txt").write_text(QUIET_EARLIER)
    (tmp_path / "run2" / "quiet.txt").write_text(QUIET_PASSED.replace(" swap_used_kb=0 pswpout_delta=0", ""))
    (tmp_path / "run3" / "quiet.txt").write_text(QUIET_PASSED)
    _sysmon(tmp_path / "run3")
    block = generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)
    assert (
        "- run1: quieted, every QUIET gate passed, recorded before the memory, swap and temperature reads "
        "(its gate lines predate the count of allowed timers);" in block
    )
    assert "- run2: quieted, every QUIET gate passed, recorded before the memory, swap and temperature reads;" in block


def test_the_gate_terms_and_each_runs_values_come_from_the_passing_lines(tmp_path):
    for name, memory in (("run3", "6100000"), ("run4", "6200000")):
        _copy_runs(generate_table.RUNS_DIR, tmp_path / name)
        (tmp_path / name / "quiet.txt").write_text(
            QUIET_PASSED.replace("mem_available_kb=6000000", f"mem_available_kb={memory}")
        )
        _sysmon(tmp_path / name)
    block = generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)
    assert (
        "0 kB of swap used, 0 pages swapped out during the settle; 3 scheduled jobs allowed by name; load1 below "
        "1.0; available memory at least 5859375 kB." in block
    )
    assert "| run4 | bench_int8 | 1 | 0.80 | 6200000 |" in block and "| run3 | start | 1 | 0.80 | 6100000 |" in block
    assert "long-running sessions" not in block and "5 s of CPU" not in block


@pytest.mark.parametrize(
    "change",
    [
        ("swap_used_kb=0", "swap_used_kb=256"),
        ("mem_min_kb=5859375", "mem_min_kb=1"),
        ("busy_services=0", "busy_services=1"),
    ],
)
def test_a_passing_line_that_contradicts_a_term_stops_the_generator(tmp_path, change):
    for name in ("run3", "run4"):
        _copy_runs(generate_table.RUNS_DIR, tmp_path / name)
        _sysmon(tmp_path / name)
    (tmp_path / "run3" / "quiet.txt").write_text(QUIET_PASSED)
    (tmp_path / "run4" / "quiet.txt").write_text(QUIET_PASSED.replace(*change, 1))
    with pytest.raises(generate_table.TableError, match="passing QUIET line"):
        generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)


def test_the_headline_is_the_median_of_the_repeat_runs(tmp_path):
    for name, scale in (("run1", 0.8), ("run2", 1.0), ("run3", 1.3)):
        _copy_runs(generate_table.RUNS_DIR, tmp_path / name, scale_power=scale)
        (tmp_path / name / "quiet.txt").write_text(QUIET_PASSED)
    chosen, runs = generate_table.headline(generate_table.RUNS_DIR, tmp_path)
    middle = generate_table.select(generate_table.load_logs(tmp_path / "run2"))
    for precision in generate_table.PRECISIONS:
        key = ("benchmark", precision)
        assert chosen[key]["results"]["avg_power_w"] == middle[key]["results"]["avg_power_w"]
    block = generate_table.build_block(generate_table.RUNS_DIR, tmp_path)
    assert "Each cell is the median over the n = 3 quieted runs" in block and "0.2.0 plans 5 or more" in block
    assert "- run1: FP16 benchmark:" in block and "FP16 min-max over the 3 runs:" in block


def _benchmark_dir(directory, power, fps):
    directory.mkdir()
    end_to_end = {"p50_ms": 1000.0 / fps, "p90_ms": 1000.0 / fps, "p99_ms": 1000.0 / fps, "fps": fps}
    log = make_log("benchmark", "fp16", results={"avg_power_w": power, "end_to_end": end_to_end})
    (directory / "benchmark.json").write_text(json.dumps(log))
    return generate_table.select(generate_table.load_logs(directory))


def test_energy_per_frame_is_power_over_the_end_to_end_rate(tmp_path):
    chosen = _benchmark_dir(tmp_path / "one", 7.25, 20.0)
    assert chosen[("benchmark", "fp16")]["results"][generate_table.ENERGY] == pytest.approx(0.3625)
    row = generate_table._row(chosen, "fp16").split(" | ")
    header = generate_table.HEADER.split(" | ")
    assert row[header.index("End-to-end energy per frame (J)")] == "0.362"
    # Engine FPS stays beside the engine latency, apart from power, which sits with the end-to-end columns.
    assert (
        header.index("Engine-only bound FPS (1 / engine mean latency)") == header.index("Engine p50/p90/p99 (ms)") + 1
    )
    assert header.index("Avg power VDD_IN (W)") == header.index("End-to-end FPS") + 1
    unread = _benchmark_dir(tmp_path / "two", "UNREADABLE", 20.0)
    assert unread[("benchmark", "fp16")]["results"][generate_table.ENERGY] == "UNREADABLE"


def test_the_energy_median_is_the_median_of_each_runs_figure(tmp_path):
    # Per run: 6/10 = 0.6, 7/30 = 0.233 and 9/14 = 0.643, median 0.6; the medians' ratio, 7/14 = 0.5, is not it.
    runs = [
        _benchmark_dir(tmp_path / f"run{n}", power, fps)
        for n, (power, fps) in enumerate([(6.0, 10.0), (7.0, 30.0), (9.0, 14.0)])
    ]
    medians = generate_table.median_chosen(runs)
    assert medians[("benchmark", "fp16")]["results"][generate_table.ENERGY] == pytest.approx(0.6)


def test_a_runs_directory_without_repeats_gives_the_single_run_table(tmp_path):
    for index, log in enumerate([make_log("eval", "fp16"), make_log("benchmark", "fp16")]):
        (tmp_path / f"{index}.json").write_text(json.dumps(log))
    assert "Each cell is the median" not in generate_table.build_block(tmp_path)


def _sysmon(run, swap_at_start=0, pswpout=(100, 100), sha=None):
    folder = run / "sysmon"
    folder.mkdir()
    sha = sha or generate_table.SYSMON_SHA256
    for precision in generate_table.PRECISIONS:
        (folder / f"r9-bench_{precision}.txt").write_text(
            f"SYSMON sha256={sha} interval_s=1\n"
            f"SYS 2026-01-01T00:00:00Z mem_available_kb=4096000 swap_used_kb={swap_at_start} pswpin=5 "
            f"pswpout={pswpout[0]} cpu-thermal_mc=45000 gpu-thermal_mc=44000\n"
            f"SYS 2026-01-01T00:00:01Z mem_available_kb=3072000 swap_used_kb={swap_at_start} pswpin=5 "
            f"pswpout={pswpout[1]} cpu-thermal_mc=51500 gpu-thermal_mc=50000\n"
        )


def test_recorded_runs_are_judged_and_unrecorded_ones_shown_apart(tmp_path):
    for name in ("run1", "run2", "run3", "run4", "run5"):
        _copy_runs(generate_table.RUNS_DIR, tmp_path / name)
        (tmp_path / name / "quiet.txt").write_text(QUIET_PASSED)
    for name in ("run3", "run4", "run5"):
        _sysmon(tmp_path / name)
    block = generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)
    assert "R-11 checks that the 3 quieted runs run3, run4, run5" in block
    assert "runs run1, run2 were quieted but recorded before the memory, swap and temperature reads" in block
    assert "- run3: quieted, every QUIET gate passed;" in block
    header = next(line for line in block.splitlines() if line.startswith("| Metric |"))
    assert header.endswith("| R-11 | run1 | run2 | earlier run |")
    assert "| run3 | FP16 | 0 | 0 | 3000 | cpu-thermal 51.5, gpu-thermal 50.0 |" in block
    chosen, runs = generate_table.headline(generate_table.RUNS_DIR, tmp_path)
    assert [name for name, _ in runs] == ["run3", "run4", "run5"]


def test_a_failed_or_attempt_directory_is_never_read(tmp_path):
    for name in ("run1", "run2", "run3-failed", "run3-attempt1", "run10"):
        (tmp_path / name).mkdir()
    (tmp_path / "run3-attempt1-quiet.txt").write_text("QUIET start FAIL\n")
    assert [path.name for path in generate_table.repeat_dirs(tmp_path)] == ["run1", "run10", "run2"]


@pytest.mark.parametrize("sysmon", [{"swap_at_start": 2048}, {"pswpout": (100, 103)}])
def test_swap_in_use_or_a_swap_out_stops_the_generator(tmp_path, sysmon):
    _copy_runs(generate_table.RUNS_DIR, tmp_path / "run3")
    (tmp_path / "run3" / "quiet.txt").write_text(QUIET_PASSED)
    _sysmon(tmp_path / "run3", **sysmon)
    with pytest.raises(generate_table.TableError, match="judged run run3 is not quieted .not quieted, swap was in use"):
        generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)


def test_each_run_shows_its_first_sample(tmp_path):
    _copy_runs(generate_table.RUNS_DIR, tmp_path / "run3")
    (tmp_path / "run3" / "quiet.txt").write_text(QUIET_PASSED)
    _sysmon(tmp_path / "run3")
    block = generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)
    assert "| run3 | FP16 | 0 | 0 | 3000 |" in block
    assert (
        "- run3 first sample, 2026-01-01T00:00:00Z: available memory 4000 MiB, swap used 0 kB, temperatures (C) "
        "cpu-thermal 45.0, gpu-thermal 44.0." in block
    )


def test_a_sysmon_file_from_another_sampler_is_refused(tmp_path):
    _copy_runs(generate_table.RUNS_DIR, tmp_path / "run3")
    (tmp_path / "run3" / "quiet.txt").write_text(QUIET_PASSED)
    _sysmon(tmp_path / "run3", sha="0" * 64)
    with pytest.raises(generate_table.TableError, match="does not name the recorded sampler"):
        generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)


def test_a_quiet_line_naming_another_load_bound_is_refused(tmp_path):
    _copy_runs(generate_table.RUNS_DIR, tmp_path / "run1")
    (tmp_path / "run1" / "quiet.txt").write_text(QUIET_PASSED.replace("bound=1.0", "bound=3.0", 1))
    with pytest.raises(generate_table.TableError, match="load bound other than 1.0"):
        generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)


def test_a_further_run_outside_a_tolerance_is_reported_out_and_not_met(tmp_path):
    _copy_runs(generate_table.RUNS_DIR, tmp_path / "run1")
    _copy_runs(generate_table.RUNS_DIR, tmp_path / "run2", scale_power=1.5)
    for name in ("run1", "run2"):
        (tmp_path / name / "quiet.txt").write_text(QUIET_PASSED)
    block = generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)
    row = next(line for line in block.splitlines() if line.startswith("| avg_power_w | FP16 |"))
    assert "| 10% | OUT |" in row
    assert "R-11 not met for avg_power_w FP16" in block and "avg_power_w FP32" in block
    assert compare_logs.TOLERANCES["avg_power_w"] == {"relative": 0.10}


def test_editing_a_number_in_the_int8_comparison_is_detected():
    text = generate_table.README.read_text()
    block = generate_table.readme_block(text, generate_table.INT8_MARKERS)
    number = re.search(r"\d+\.\d\d", block).group()
    edited = block.replace(number, number[:-1] + ("1" if number[-1] != "1" else "2"), 1)
    assert generate_table.readme_matches(text)
    assert not generate_table.readme_matches(text.replace(block, edited))


@pytest.mark.parametrize("missing", ["benchmark_int8", "eval_fp16", "build_int8", "gpu_check_fp32"])
def test_a_judged_run_missing_a_log_stops_the_generator(tmp_path, missing):
    for name in ("run1", "run2"):
        _copy_runs(generate_table.RUNS_DIR, tmp_path / name)
        (tmp_path / name / "quiet.txt").write_text(QUIET_PASSED)
    removed = sorted((tmp_path / "run2").glob(f"{missing}_*.json"))
    assert len(removed) == 1
    removed[0].unlink()
    kind, precision = missing.rsplit("_", 1)
    for build in (generate_table.build_repeat_block, generate_table.build_block):
        with pytest.raises(generate_table.TableError, match=f"judged run run2 has no clean log for {kind} {precision}"):
            build(generate_table.RUNS_DIR, tmp_path)


def _set_version(run, version):
    for path in run.glob("*.json"):
        log = json.loads(path.read_text())
        log["environment"]["peddet_orin"] = version
        path.write_text(json.dumps(log))


def test_the_commit_and_package_version_come_from_the_judged_logs(tmp_path):
    for name in ("run1", "run2"):
        _copy_runs(generate_table.RUNS_DIR, tmp_path / name)
        (tmp_path / name / "quiet.txt").write_text(QUIET_PASSED)
        _set_version(tmp_path / name, "9.8.7")
    commit = generate_table.select(generate_table.load_logs(tmp_path / "run1"))[("eval", "fp16")]["commit"]
    block = generate_table.build_block(generate_table.RUNS_DIR, tmp_path)
    assert (
        f"The judged runs were made at commit `{commit[:7]}` with package version 9.8.7, as their logs record." in block
    )
    _set_version(tmp_path / "run2", "9.8.8")
    with pytest.raises(generate_table.TableError, match="1 commits and 2 package versions"):
        generate_table.build_block(generate_table.RUNS_DIR, tmp_path)


def test_the_readme_names_no_commit_or_version_of_the_judged_runs_by_hand():
    text = generate_table.README.read_text()
    outside = text.replace(generate_table.readme_block(text), "")
    assert "made at commit `" not in outside and "with package version" not in outside


def test_equal_detection_counts_read_as_many_as(tmp_path):
    _copy_runs(generate_table.RUNS_DIR, tmp_path / "run1")
    (tmp_path / "run1" / "quiet.txt").write_text(QUIET_PASSED)
    logs = {path: json.loads(path.read_text()) for path in (tmp_path / "run1").glob("eval_*.json")}
    count = next(log for log in logs.values() if log["precision"] == "fp16")["results"]["detections"]
    for path, log in logs.items():
        log["results"]["detections"] = count
        path.write_text(json.dumps(log))
    block = generate_table.build_int8_block(generate_table.RUNS_DIR, tmp_path)
    assert f"INT8 yields as many person detections after NMS on val2017 as FP16, {count} against {count}," in block
    assert "Whether" not in block


def _edit_logs(run, kind, precision, edit):
    for path in run.glob(f"{kind}_{precision}_*.json"):
        log = json.loads(path.read_text())
        edit(log["results"])
        path.write_text(json.dumps(log))


def test_the_int8_block_does_not_offer_the_repeats_overlap_as_support():
    # The repeats of a run share one process; the runs differ more than the repeats do, so the block does not argue
    # from the per-repeat ranges.
    block = generate_table.build_int8_block()
    assert "per-repeat" not in block and "overlap" not in block


def test_the_postprocess_hypothesis_follows_the_detection_counts(tmp_path):
    _copy_runs(generate_table.RUNS_DIR, tmp_path / "run1")
    (tmp_path / "run1" / "quiet.txt").write_text(QUIET_PASSED)
    _edit_logs(tmp_path / "run1", "eval", "int8", lambda results: results.update(detections=1))
    block = generate_table.build_int8_block(generate_table.RUNS_DIR, tmp_path)
    assert "INT8 yields fewer person detections" in block
    assert "Whether fewer detections give the postprocess less work during the benchmark is a hypothesis" in block


def test_the_thermal_zone_names_come_from_the_records(tmp_path):
    _copy_runs(generate_table.RUNS_DIR, tmp_path / "run3")
    (tmp_path / "run3" / "quiet.txt").write_text(QUIET_PASSED)
    _sysmon(tmp_path / "run3")
    block = generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)
    assert "The thermal zones are the ones whose readings the records hold: cpu-thermal, gpu-thermal." in block
    assert "cv0" not in block


def test_judged_runs_whose_samplers_name_two_intervals_stop_the_generator(tmp_path):
    for name in ("run3", "run4"):
        _copy_runs(generate_table.RUNS_DIR, tmp_path / name)
        (tmp_path / name / "quiet.txt").write_text(QUIET_PASSED)
        _sysmon(tmp_path / name)
    for path in (tmp_path / "run4" / "sysmon").glob("*.txt"):
        path.write_text(path.read_text().replace("interval_s=1", "interval_s=2", 1))
    assert generate_table.sampler_intervals([tmp_path / "run3", tmp_path / "run4"]) == {"1", "2"}
    with pytest.raises(generate_table.TableError, match="samplers name 2 intervals: 1, 2"):
        generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)


def _job_sysmon(run, job, memory_kb, pswpout):
    folder = run / "sysmon"
    folder.mkdir(exist_ok=True)
    sha = generate_table.SYSMON_SHA256
    lines = [f"SYSMON sha256={sha} interval_s=1"]
    for second, (memory, count) in enumerate(zip(memory_kb, pswpout, strict=True)):
        lines.append(
            f"SYS 2026-01-01T00:00:0{second}Z mem_available_kb={memory} swap_used_kb=0 pswpin=5 "
            f"pswpout={count} cpu-thermal_mc=45000"
        )
    (folder / f"{run.name.replace('run', 'r')}-{job}.txt").write_text("\n".join(lines) + "\n")


def _ram_runs(tmp_path, build_pswpout=(7, 7, 7)):
    for name in ("run3", "run4", "run5"):
        _copy_runs(generate_table.RUNS_DIR, tmp_path / name)
        (tmp_path / name / "quiet.txt").write_text(QUIET_PASSED)
        _sysmon(tmp_path / name)
    _job_sysmon(tmp_path / "run4", "build_int8", (5242880, 4194304, 5000000), build_pswpout)
    _job_sysmon(tmp_path / "run5", "eval_fp32", (4300000, 4400000, 4500000), (9, 9, 9))


def _job_rows(block):
    return {
        tuple(line.split(" | ")[:2]): line.split(" | ")[2:]
        for line in block.splitlines()
        if line.startswith("| run") and line.count(" | ") == 3
    }


def test_each_jobs_lowest_memory_is_the_lowest_of_the_samples_during_it(tmp_path):
    _ram_runs(tmp_path)
    rows = _job_rows(generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path))
    assert rows[("| run4", "build_int8")][0] == "4096"
    assert rows[("| run5", "eval_fp32")][0] == "4199"
    assert rows[("| run3", "bench_fp16")][0] == "3000"
    assert len(rows) == 3 + 3 + 3 + 2


def test_each_jobs_swap_outs_are_its_pswpout_delta(tmp_path):
    _ram_runs(tmp_path, build_pswpout=(7, 9, 12))
    rows = _job_rows(generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path))
    assert rows[("| run4", "build_int8")][1] == "5 |"
    assert rows[("| run5", "eval_fp32")][1] == "0 |"


def test_the_ram_sentence_gives_the_lowest_job_or_each_swap_out(tmp_path):
    _ram_runs(tmp_path)
    block = generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)
    assert block.endswith(
        "RAM was not a constraint in runs 3-5: the lowest available memory during any job was "
        "3000 MiB, and 0 pages were swapped out."
    )
    _job_sysmon(tmp_path / "run4", "build_int8", (5242880, 4194304, 5000000), (7, 9, 12))
    block = generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)
    assert block.endswith("run4 build_int8 swapped out 5 pages.") and "RAM was not a constraint" not in block


def test_a_missing_sysmon_file_is_named_as_missing_and_not_as_swap_in_use(tmp_path):
    _copy_runs(generate_table.RUNS_DIR, tmp_path / "run3")
    (tmp_path / "run3" / "quiet.txt").write_text(QUIET_PASSED)
    _sysmon(tmp_path / "run3")
    (tmp_path / "run3" / "sysmon" / "r9-bench_int8.txt").unlink()
    with pytest.raises(generate_table.TableError) as raised:
        generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)
    assert "no single sysmon file with samples for the INT8 benchmark job" in str(raised.value)
    assert "swap was in use" not in str(raised.value)


def _repeat_runs(tmp_path, names=("run3", "run4")):
    for name in names:
        _copy_runs(generate_table.RUNS_DIR, tmp_path / name)
        (tmp_path / name / "quiet.txt").write_text(QUIET_PASSED)


def test_an_unread_power_mode_is_said_with_the_clock_maxima_as_evidence(tmp_path):
    _repeat_runs(tmp_path)
    for name in ("run3", "run4"):
        for precision in generate_table.PRECISIONS:
            _edit_logs(tmp_path / name, "benchmark", precision, lambda results: results.update(power_mode="UNREADABLE"))
    block = generate_table.build_block(generate_table.RUNS_DIR, tmp_path)
    earlier = generate_table.select(generate_table.load_logs(generate_table.RUNS_DIR))[("benchmark", "fp16")]
    gpu = earlier["results"]["gpu_clock"]["max_hz"] // 1_000_000
    assert "The judged runs' power mode was not read: 6 of their 6 benchmark logs record `UNREADABLE`" in block
    assert f"clock maxima of every judged benchmark: GPU {gpu} MHz, CPU policy0 " in block
    assert "MAXN_SUPER" not in block.split("whose power mode reads")[0]


def test_a_judged_benchmark_whose_clock_maxima_differ_from_the_earlier_runs_stops_the_generator(tmp_path):
    _repeat_runs(tmp_path)
    _edit_logs(tmp_path / "run4", "benchmark", "int8", lambda results: results.update(power_mode="UNREADABLE"))
    _edit_logs(tmp_path / "run4", "benchmark", "fp32", lambda results: results["gpu_clock"].update(max_hz=624000000))
    with pytest.raises(generate_table.TableError, match="maximum clock differs from the earlier run's"):
        generate_table.build_block(generate_table.RUNS_DIR, tmp_path)


def test_a_read_power_mode_is_quoted_from_the_judged_logs(tmp_path):
    _repeat_runs(tmp_path)
    block = generate_table.build_block(generate_table.RUNS_DIR, tmp_path)
    assert "The judged runs' power mode, as `nvpmodel -q` reported it:" in block


def test_the_int8_ap_difference_follows_from_the_shown_figures(tmp_path):
    _repeat_runs(tmp_path, ("run3",))
    _edit_logs(tmp_path / "run3", "eval", "fp16", lambda results: results.update(ap=0.280059))
    _edit_logs(tmp_path / "run3", "eval", "int8", lambda results: results.update(ap=0.267430))
    block = generate_table.build_block(generate_table.RUNS_DIR, tmp_path)
    assert "| 28.01 |" in block and "| 26.74 |" in block
    assert "INT8 person AP differs from FP16 by -1.27 points." in block


def test_a_zero_deviation_has_no_sign_and_no_line_ends_in_a_space(tmp_path):
    _repeat_runs(tmp_path)
    block = generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)
    assert "(-0.00)" not in block and "(+0.00)" not in block and "(0.00)" in block
    assert "(-0.0%)" not in block and "(+0.0%)" not in block
    assert not any(line.endswith(" ") for line in block.splitlines())
    assert generate_table._signed(-0.001, 2) == "0.00" and generate_table._signed(-0.012, 2) == "-0.01"


def test_the_int8_ap_sentence_names_each_runs_own_engine(tmp_path):
    _repeat_runs(tmp_path)
    _edit_logs(tmp_path / "run4", "eval", "int8", lambda results: results.update(ap=0.2690))
    block = generate_table.build_block(generate_table.RUNS_DIR, tmp_path)
    assert (
        "INT8 person AP is 26.83-26.90 across the 2 judged runs and 26.83 in the earlier run; each run builds its "
        "own INT8 engine, so each score comes from a separate build." in block
    )


def test_the_changelog_names_the_commits_the_logs_record():
    entry = generate_table.README.with_name("CHANGELOG.md").read_text().split("## [0.1.1]", 1)[1].split("\n## [", 1)[0]
    _, runs = generate_table.headline()
    commit, _ = generate_table.provenance(runs)
    logs = generate_table.select(generate_table.load_logs(generate_table.RUNS_DIR))
    earlier = {log["commit"][:7] for log in logs.values()}
    assert re.findall(r"judged quieted runs at commit `([0-9a-f]{7})`", entry) == [commit[:7]]
    assert re.findall(r"one run at `([0-9a-f]{7})`", entry) == sorted(earlier)


def test_the_judged_runs_paragraph_ends_before_the_gate_paragraph():
    block = generate_table.build_repeat_block()
    first, second, *_ = block.split("\n\n")
    assert first.endswith("and not judged.") and second.startswith("Each judged run's QUIET gate")


ENGINE_SHA256 = "e" * 64


def _add_tensorrt_fp32(run_dir, kinds=("benchmark", "eval", "build")):
    """Copy a run's FP16 logs of the given kinds as TensorRT FP32 logs, with their runtime unchanged."""
    for kind in kinds:
        (source,) = sorted(run_dir.glob(f"{kind}_fp16_*.json"))
        log = json.loads(source.read_text())
        log["precision"] = "fp32-trt"
        # The engine these logs name, as a TensorRT FP32 build records it with the flags it was built with.
        log["results"]["engine_sha256"] = ENGINE_SHA256
        if kind == "build":
            log["results"]["builder_flags"] = []
        (run_dir / source.name.replace("_fp16_", "_fp32-trt_")).write_text(json.dumps(log))
    quiet = run_dir / "quiet.txt"
    if "benchmark" in kinds and quiet.is_file():
        # A quieted run passes a gate before each benchmark it publishes, this one too.
        gate = "".join(line for line in QUIET_PASSED.splitlines(keepends=True) if " bench_fp16 " in line)
        quiet.write_text(quiet.read_text() + gate.replace("bench_fp16", "bench_fp32-trt"))


def _judged(tmp_path, names=("run1", "run2")):
    for name in names:
        _copy_runs(generate_table.RUNS_DIR, tmp_path / name)
        (tmp_path / name / "quiet.txt").write_text(QUIET_PASSED)


def test_without_tensorrt_fp32_logs_its_row_is_left_out_with_one_note(tmp_path):
    _judged(tmp_path)
    block = generate_table.build_block(generate_table.RUNS_DIR, tmp_path)
    assert "| GPU, PyTorch FP32 (PyTorch baseline) |" in block
    assert "TensorRT FP32" not in "".join(line for line in block.splitlines() if line.startswith("| GPU"))
    assert block.count(generate_table.TENSORRT_FP32_PENDING) == 1
    readme = generate_table.README.read_text()
    measured = ("benchmark", "fp32-trt") in generate_table.headline()[0]
    # The committed README carries the note exactly when the committed judged runs lack the row.
    assert readme.count(generate_table.TENSORRT_FP32_PENDING) == (0 if measured else 1)


def test_tensorrt_fp32_in_every_judged_run_gives_the_precision_baseline_row(tmp_path):
    _judged(tmp_path)
    for name in ("run1", "run2"):
        _add_tensorrt_fp32(tmp_path / name)
    block = generate_table.build_block(generate_table.RUNS_DIR, tmp_path)
    rows = [line for line in block.splitlines() if line.startswith("| GPU")]
    assert [row.split(" | ")[0] for row in rows] == [
        "| GPU, PyTorch FP32 (PyTorch baseline)",
        "| GPU, TensorRT FP32 (precision baseline)",
        "| GPU, TensorRT FP16",
        "| GPU, TensorRT INT8",
    ]
    assert generate_table.TENSORRT_FP32_PENDING not in block
    assert "TensorRT FP32 min-max over the 2 runs: ap " in block
    repeat = generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)
    assert "| ap | TensorRT FP32 |" in repeat and "| engine_p50_ms | TensorRT FP32 |" in repeat


def test_tensorrt_fp32_in_only_some_judged_runs_stops_the_generator(tmp_path):
    _judged(tmp_path)
    _add_tensorrt_fp32(tmp_path / "run2")
    for build in (generate_table.build_block, generate_table.build_repeat_block):
        with pytest.raises(generate_table.TableError, match="TensorRT FP32 logs are in 1 of the 2 judged runs"):
            build(generate_table.RUNS_DIR, tmp_path)


def test_a_judged_run_with_part_of_tensorrt_fp32_stops_the_generator(tmp_path):
    _judged(tmp_path)
    _add_tensorrt_fp32(tmp_path / "run1")
    _add_tensorrt_fp32(tmp_path / "run2", kinds=("benchmark", "eval"))
    with pytest.raises(generate_table.TableError, match="judged run run2 has some TensorRT FP32 logs but no clean log"):
        generate_table.build_block(generate_table.RUNS_DIR, tmp_path)


DEPLOY_SETTINGS = {
    "score_threshold": 0.5,
    "nms_iou_threshold": 0.55,
    "top_k_per_class": 300,
    "detections_per_image": 300,
    "num_classes": 91,
    "kept_labels": [1],
}


STANDARD_SETTINGS = {key: value for key, value in DEPLOY_SETTINGS.items() if key != "kept_labels"}
STANDARD_SETTINGS["score_threshold"] = 0.001


def _add_deploy(run_dir, precisions=generate_table.TABLE_PRECISIONS, scale=0.9, change=None):
    """Each precision's benchmark log, end-to-end times scaled, as a deployment-style log; the main benchmark log
    gains the standard settings and a postprocess stage of 2.0 ms, the deploy log one of 0.5 ms. ``change`` edits
    each deploy log before it is written."""
    for precision in precisions:
        (source,) = sorted(run_dir.glob(f"benchmark_{precision}_*.json"))
        main = json.loads(source.read_text())
        main["results"]["postprocess_settings"] = STANDARD_SETTINGS
        main["results"]["stages"] = {"postprocess": {"p50_ms": 2.0}}
        source.write_text(json.dumps(main))
        log = json.loads(json.dumps(main))
        log["kind"] = "benchmark_deploy"
        log["results"]["end_to_end"] = {key: value * scale for key, value in log["results"]["end_to_end"].items()}
        log["results"]["postprocess_settings"] = dict(DEPLOY_SETTINGS)
        log["results"]["stages"] = {"postprocess": {"p50_ms": 0.5}}
        if change is not None:
            change(log)
        (run_dir / source.name.replace("benchmark_", "benchmark_deploy_")).write_text(json.dumps(log))


def test_without_deploy_logs_the_deploy_block_says_so_in_one_line(tmp_path):
    _judged(tmp_path)
    assert generate_table.build_deploy_block(generate_table.RUNS_DIR, tmp_path) == generate_table.DEPLOY_PENDING
    readme = generate_table.README.read_text()
    measured = (generate_table.DEPLOY, "fp16") in generate_table.headline()[0]
    # The committed README says so exactly when the committed judged runs carry no deploy logs.
    shown = generate_table.readme_block(readme, generate_table.DEPLOY_MARKERS)
    assert (shown != generate_table.DEPLOY_PENDING) if measured else (shown == generate_table.DEPLOY_PENDING)
    # The block sits right after the results table.
    after = readme.split(generate_table.END_MARKER, 1)[1]
    assert after.index(generate_table.DEPLOY_MARKERS[0]) < after.index("\n## ")


def test_deploy_logs_in_every_judged_run_give_their_own_block_and_leave_the_table_alone(tmp_path):
    _judged(tmp_path)
    before = generate_table.build_block(generate_table.RUNS_DIR, tmp_path)
    repeat_before = generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)
    for name in ("run1", "run2"):
        _add_tensorrt_fp32(tmp_path / name)
        _add_deploy(tmp_path / name)
    block = generate_table.build_deploy_block(generate_table.RUNS_DIR, tmp_path)
    rows = [line for line in block.splitlines() if line.startswith("| GPU")]
    assert [row.split(" | ")[0] for row in rows] == [
        "| GPU, PyTorch FP32 (PyTorch baseline)",
        "| GPU, TensorRT FP32 (precision baseline)",
        "| GPU, TensorRT FP16",
        "| GPU, TensorRT INT8",
    ]
    assert block.startswith("Each cell is the median over the 2 judged runs")
    assert "labels kept 1 (COCO category 1, person), score threshold 0.5, NMS IoU threshold 0.55" in block
    assert "and not tuned on the results" in block
    fp16 = generate_table.headline(generate_table.RUNS_DIR, tmp_path)[0][("benchmark", "fp16")]["results"]
    fp16_row = next(row for row in rows if row.startswith("| GPU, TensorRT FP16"))
    assert f" {fp16['end_to_end']['p50_ms'] * 0.9:.1f} / " in fp16_row
    assert "benchmark_deploy" not in generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)
    after = generate_table.build_block(generate_table.RUNS_DIR, tmp_path)
    assert [line for line in after.splitlines() if "FP16" in line and line.startswith("| GPU")] == [
        line for line in before.splitlines() if "FP16" in line and line.startswith("| GPU")
    ]
    assert repeat_before.count("| FP16 |") == generate_table.build_repeat_block(
        generate_table.RUNS_DIR, tmp_path
    ).count("| FP16 |")


def test_deploy_logs_without_stages_give_a_missing_postprocess_cell(tmp_path):
    _judged(tmp_path)
    for name in ("run1", "run2"):
        _add_tensorrt_fp32(tmp_path / name)
        _add_deploy(tmp_path / name, change=lambda log: log["results"].pop("stages"))
    block = generate_table.build_deploy_block(generate_table.RUNS_DIR, tmp_path)
    rows = [line for line in block.splitlines() if line.startswith("| GPU")]
    assert len(rows) == 4 and all(f" {generate_table.MISSING} " in row for row in rows)


def test_deploy_logs_in_only_some_judged_runs_stop_the_generator(tmp_path):
    _judged(tmp_path)
    _add_deploy(tmp_path / "run1", precisions=generate_table.PRECISIONS)
    with pytest.raises(generate_table.TableError, match="judged run run1 has some deployment-style benchmark logs"):
        generate_table.build_deploy_block(generate_table.RUNS_DIR, tmp_path)
    _add_tensorrt_fp32(tmp_path / "run1")
    _add_tensorrt_fp32(tmp_path / "run2")
    _add_deploy(tmp_path / "run1", precisions=["fp32-trt"])
    with pytest.raises(generate_table.TableError, match="deployment-style benchmark logs are in 1 of the 2 judged"):
        generate_table.build_deploy_block(generate_table.RUNS_DIR, tmp_path)


def test_the_deploy_block_shows_both_postprocess_stages_and_where_gates_are_read(tmp_path):
    _judged(tmp_path)
    for name in ("run1", "run2"):
        _add_tensorrt_fp32(tmp_path / name)
        _add_deploy(tmp_path / name)
    block = generate_table.build_deploy_block(generate_table.RUNS_DIR, tmp_path)
    assert "| Postprocess p50 (ms) | Main benchmark postprocess p50 (ms) |" in block
    assert all(row.endswith(" | 0.50 | 2.00 |") for row in block.splitlines() if row.startswith("| GPU"))
    assert "No recall or AP is reported at this threshold." in block
    assert (
        "The gate and sampler tables below list the deployment-style jobs' gates and samples beside the main jobs'"
        in block
    )


def _set(path, value):
    """A change that sets results[path[0]][path[1]]... to value."""

    def change(log):
        target = log
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return change


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_set(("results", "postprocess_settings", "score_threshold"), 0.4), "keeps labels .1. at score threshold 0.4"),
        (_set(("results", "postprocess_settings", "kept_labels"), [1, 2]), "keeps labels .1, 2. at score threshold"),
        (_set(("results", "postprocess_settings", "nms_iou_threshold"), 0.5), "nms_iou_threshold differ from the main"),
        (_set(("results", "postprocess_settings", "top_k_per_class"), 100), "top_k_per_class differ from the main"),
        (_set(("results", "postprocess_settings", "detections_per_image"), 10), "detections_per_image differ"),
        (_set(("results", "runtime"), "pytorch-cpu"), "deployment-style runtime pytorch-cpu differs from the main"),
        (_set(("iterations", "timed"), 7), "deployment-style iterations .* differs from the main benchmark's"),
    ],
    ids=["threshold", "labels", "nms", "top-k", "cap", "runtime", "iterations"],
)
def test_a_deploy_log_that_does_not_match_the_deploy_constants_or_its_main_benchmark_stops(tmp_path, change, message):
    _judged(tmp_path)
    for name in ("run1", "run2"):
        _add_tensorrt_fp32(tmp_path / name)
        _add_deploy(tmp_path / name, change=change if name == "run2" else None)
    for build in (generate_table.build_deploy_block, generate_table.build_block):
        with pytest.raises(generate_table.TableError, match=message):
            build(generate_table.RUNS_DIR, tmp_path)


def test_a_deploy_log_without_its_main_benchmark_stops(tmp_path):
    _judged(tmp_path, names=("run1",))
    _add_deploy(tmp_path / "run1", precisions=("fp16",))
    (main,) = (tmp_path / "run1").glob("benchmark_fp16_*.json")
    main.unlink()
    with pytest.raises(generate_table.TableError, match="FP16 deployment-style log has no main benchmark log"):
        generate_table.select(generate_table.load_logs(tmp_path / "run1"))


@pytest.mark.parametrize("group", ["TensorRT FP32", "deployment-style benchmark"])
def test_a_partial_group_in_the_runs_dir_stops_the_generator_too(tmp_path, group):
    runs = tmp_path / "runs"
    _copy_runs(generate_table.RUNS_DIR, runs)
    if group == "TensorRT FP32":
        _add_tensorrt_fp32(runs, kinds=("benchmark", "eval"))
    else:
        _add_deploy(runs, precisions=("fp16",))
    with pytest.raises(generate_table.TableError, match=f"runs/ has some {group} logs but no clean log for"):
        generate_table.build_block(runs)


def test_tensorrt_rows_must_name_one_engine_and_fp32_no_reduced_precision(tmp_path):
    _judged(tmp_path, names=("run1",))
    _add_tensorrt_fp32(tmp_path / "run1")
    chosen = generate_table.select(generate_table.load_logs(tmp_path / "run1"))
    generate_table.check_engines(chosen)
    other = {key: json.loads(json.dumps(log)) for key, log in chosen.items()}
    other[("benchmark", "fp32-trt")]["results"]["engine_sha256"] = "f" * 64
    with pytest.raises(generate_table.TableError, match="name 2 engines"):
        generate_table.check_engines(other)
    flagged = {key: json.loads(json.dumps(log)) for key, log in chosen.items()}
    flagged[("build", "fp32-trt")]["results"]["builder_flags"] = ["TF32"]
    with pytest.raises(generate_table.TableError, match="builder flags"):
        generate_table.check_engines(flagged)


def test_a_judged_run_without_a_gate_before_a_published_benchmark_is_not_quieted(tmp_path):
    _copy_runs(generate_table.RUNS_DIR, tmp_path / "run1")
    gate = "".join(line for line in QUIET_PASSED.splitlines(keepends=True) if " bench_int8 " not in line)
    (tmp_path / "run1" / "quiet.txt").write_text(gate)
    with pytest.raises(generate_table.TableError, match="not quieted .not quieted, no QUIET gate for bench_int8"):
        generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)


@pytest.mark.parametrize(
    ("field", "value", "term"),
    [("load1=0.80", "load1=1.20", "load1"), ("mem_available_kb=6000000", "mem_available_kb=5000000", "mem_available")],
)
def test_a_pass_whose_own_line_breaks_a_term_is_not_quieted(tmp_path, field, value, term):
    # The PASS word is not taken on trust: the passing try line's own fields are judged again.
    _copy_runs(generate_table.RUNS_DIR, tmp_path / "run1")
    (tmp_path / "run1" / "quiet.txt").write_text(QUIET_PASSED.replace(field, value, 2))
    with pytest.raises(generate_table.TableError, match=f"breaks its own {term} term"):
        generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)


def test_a_log_naming_no_engine_beside_logs_that_name_one_stops_the_generator(tmp_path):
    _copy_runs(generate_table.RUNS_DIR, tmp_path / "run1")
    chosen = generate_table.select(generate_table.load_logs(tmp_path / "run1"))
    generate_table.check_engines(chosen)
    for kind in ("eval", "benchmark"):
        mixed = {key: json.loads(json.dumps(log)) for key, log in chosen.items()}
        mixed[(kind, "fp16")]["results"]["engine_sha256"] = "a" * 64
        with pytest.raises(generate_table.TableError, match="FP16 logs name an engine in 1 of"):
            generate_table.check_engines(mixed)


def test_the_gate_block_counts_the_runs_with_a_gate_below_the_earlier_bound(tmp_path):
    for name, memory in (("run3", "6100000"), ("run4", "6400000")):
        _copy_runs(generate_table.RUNS_DIR, tmp_path / name)
        (tmp_path / name / "quiet.txt").write_text(
            QUIET_PASSED.replace("mem_available_kb=6000000", f"mem_available_kb={memory}")
        )
        _sysmon(tmp_path / name)
    block = generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)
    assert "1 of the 2 judged runs had a gate below the earlier attempts' bound of 6.5e9 bytes, 6347657 kB," in block
    for name in ("run3", "run4"):
        quiet = tmp_path / name / "quiet.txt"
        quiet.write_text(re.sub(r"mem_available_kb=\d+", "mem_available_kb=6400000", quiet.read_text()))
    block = generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)
    assert "No judged run had a gate below the earlier attempts' bound of 6.5e9 bytes, 6347657 kB." in block
    for name in ("run3", "run4"):
        quiet = tmp_path / name / "quiet.txt"
        quiet.write_text(re.sub(r"mem_available_kb=\d+", "mem_available_kb=6000000", quiet.read_text()))
    block = generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)
    assert "Each of the 2 judged runs had a gate below the earlier attempts' bound" in block


def _tolerance_arms():
    import compare_logs

    arms = [
        ((1.05, 1.07), ("wide", "wide")),
        ((1.05, 1.30), ("wide", "band")),
        ((1.20, 1.07), ("band", "wide")),
        ((1.20, 1.30), ("band", "band")),
    ]
    for index, metric in enumerate(("engine_p50_ms", "end_to_end_p50_ms")):
        t = compare_logs.TOLERANCES[metric]["relative"]
        bound = (1 + t) / (1 - t)
        for ratio, case in ((1 + t - 1e-6, "wide"), (1 + t, "band"), (bound - 1e-6, "band"), (bound + 1e-6, "beyond")):
            ratios, cases = [1.0, 1.0], ["wide", "wide"]
            ratios[index], cases[index] = ratio, case
            arms.append((tuple(ratios), tuple(cases)))
            # INT8 faster: the same ratio the other way round reads the same case.
            arms.append(((1 / ratios[0], 1 / ratios[1]), tuple(cases)))
    return arms


@pytest.mark.parametrize(("ratios", "cases"), _tolerance_arms())
def test_the_tolerance_sentence_reads_each_latency_metric_in_one_of_three_cases(ratios, cases):
    def bench(engine_ms, end_to_end_ms):
        return {"results": {"engine": {"p50_ms": engine_ms}, "end_to_end": {"p50_ms": end_to_end_ms}}}

    chosen = {("benchmark", "fp16"): bench(4.0, 60.0), ("benchmark", "int8"): bench(4.0 * ratios[0], 60.0 * ratios[1])}
    sentence = generate_table.tolerance_sentence(chosen)
    clause = {"wide": "the {} p50 tolerance, ", "band": "the {} p50 differs by ", "beyond": "the {} p50 by "}
    assert sentence.count(" tolerances allow") == cases.count("beyond")
    for name, case in zip(("engine", "end-to-end"), cases, strict=True):
        assert clause[case].format(name) in sentence
        for other in set(clause) - {case}:
            assert clause[other].format(name) not in sentence
    assert ("R-11 cannot order INT8 and FP16: " in sentence) == ("beyond" not in cases or len(set(cases)) > 1)
    assert ("differ by more than R-11's tolerances let either move: " in sentence) == ("beyond" in cases)


@pytest.mark.parametrize("part", ["engine", "end_to_end"])
@pytest.mark.parametrize("side", ["fp16", "int8"])
@pytest.mark.parametrize("value", [0.0, None, "missing"])
def test_the_tolerance_sentence_raises_on_a_zero_or_missing_p50(part, side, value):
    def bench():
        return {"results": {"engine": {"p50_ms": 4.0}, "end_to_end": {"p50_ms": 60.0}}}

    chosen = {("benchmark", "fp16"): bench(), ("benchmark", "int8"): bench()}
    if value == "missing":
        del chosen[("benchmark", side)]["results"][part]["p50_ms"]
    else:
        chosen[("benchmark", side)]["results"][part]["p50_ms"] = value
    with pytest.raises(generate_table.TableError, match="p50 must both be positive numbers"):
        generate_table.tolerance_sentence(chosen)


# A reader who subtracts or divides the printed figures gets the printed result.
SPREAD_ROW = re.compile(
    r"^\| (?P<metric>\w+) \| (?P<precision>[^|]+?) \|.*?"
    r"\| (?P<low>\d+\.\d+)-(?P<high>\d+\.\d+) \| (?P<spread>\d+\.\d+) \|",
    re.M,
)
SHARE = re.compile(
    r"the INT8 engine p50 is \w+ than FP16's, \d+\.\d+ against (?P<engine>\d+\.\d+) ms, and its end-to-end p50 is \w+ "
    r"than FP16's, \d+\.\d+ against (?P<end_to_end>\d+\.\d+) ms;"
    r".*?The FP16 engine p50 is (?P<share>\d+(?:\.\d)?)% of its",
    re.S,
)


def spread_problems(readme: str) -> list[str]:
    """Each repeat-table row whose spread is not the difference of its printed min-max endpoints."""
    block = generate_table.readme_block(readme, generate_table.REPEAT_MARKERS)
    rows = list(SPREAD_ROW.finditer(block))
    problems = [] if rows else ["no spread rows"]
    for row in rows:
        difference = f"{float(row['high']) - float(row['low']):.2f}"
        if difference != row["spread"]:
            problems.append(f"{row['metric']} {row['precision']}: spread {row['spread']}, endpoints give {difference}")
    return problems


def share_problems(readme: str) -> list[str]:
    """The engine share sentence, read against the two FP16 p50s it prints."""
    match = SHARE.search(readme)
    if not match:
        return ["no engine-share sentence"]
    share = f"{float(match['engine']) / float(match['end_to_end']) * 100:.1f}"
    return [] if share == match["share"] else [f"share {match['share']}%, printed p50s give {share}%"]


def test_every_printed_spread_is_the_difference_of_its_printed_endpoints():
    assert spread_problems(generate_table.README.read_text()) == []


def test_a_spread_that_differs_from_its_endpoints_is_refused():
    readme = generate_table.README.read_text()
    row = next(SPREAD_ROW.finditer(generate_table.readme_block(readme, generate_table.REPEAT_MARKERS)))
    wrong = f"{float(row['spread']) + 0.01:.2f}"
    planted = readme.replace(row.group(0), row.group(0)[: -len(row["spread"]) - 2] + f"{wrong} |", 1)
    assert spread_problems(planted) != []


def test_the_engine_share_follows_the_printed_p50s():
    assert share_problems(generate_table.README.read_text()) == []


def test_an_engine_share_rounded_to_a_whole_percent_is_refused():
    readme = generate_table.README.read_text()
    match = SHARE.search(readme)
    planted = readme.replace(f"is {match['share']}% of its", f"is {float(match['share']):.0f}% of its", 1)
    assert share_problems(planted) != []


@pytest.mark.parametrize(
    ("values", "printed", "unrounded"),
    [([30.044, 30.6575], "0.62", "0.61"), ([49.4849, 49.5151], "0.04", "0.03"), ([5.7949, 5.8451], "0.06", "0.05")],
)
def test_the_spread_is_printed_from_the_rounded_endpoints(values, printed, unrounded):
    assert generate_table._range(values, 2) == f"{values[0]:.2f}-{values[1]:.2f}"
    assert generate_table._printed_spread(values, 2) == printed
    # The unrounded difference would print another figure: the case the old code got wrong.
    assert f"{max(values) - min(values):.2f}" == unrounded


@pytest.mark.parametrize(
    ("part", "whole", "share"),
    [(3.84, 58.71, "6.5"), (3.8449, 58.7149, "6.5"), (3.835, 60.0, "6.4"), (3.8359, 58.604, "6.6")],
)
def test_the_share_is_printed_to_one_decimal_from_the_rounded_values(part, whole, share):
    assert generate_table._printed_share(part, whole) == share


LOAD_NOTE = re.compile(r"one-minute CPU load before timing: (?P<load>[^,]+),")


def test_the_load_before_timing_is_printed_to_two_decimals():
    # A load of 1.027 must not read as 1.0 beside a gate bound of 1.0.
    loads = LOAD_NOTE.findall(generate_table.README.read_text())
    assert loads and all(re.fullmatch(r"\d+\.\d\d", load) for load in loads), loads


def test_the_int8_ap_sentence_names_the_superseded_runs_scores():
    sentence = next(
        line for line in generate_table.build_block().splitlines() if line.startswith("- INT8 person AP is")
    )
    superseded = generate_table.superseded_int8(generate_table.REPEATS_DIR)
    assert len(superseded) == 3
    scores = sorted({f"{log['results']['ap'] * generate_table.POINTS:.2f}" for log in superseded})
    assert f"{scores[0]} in each of the 3 superseded runs at `025171d`" in sentence
    assert "Why the superseded runs score differently from the judged runs is not known." in sentence


def test_the_int8_ap_sentence_names_the_attempts_own_int8_builds():
    sentence = next(
        line for line in generate_table.build_block().splitlines() if line.startswith("- INT8 person AP is")
    )
    attempts = generate_table.attempt_int8(generate_table.REPEATS_DIR)
    assert [name for name, _ in attempts] == ["run1", "run2", "run3-attempt2", "run6-window1"]
    assert sentence.endswith(
        " The attempts' own INT8 builds scored 26.74 in `runs-attempts/run1/` at `025171d`, 26.74 in "
        "`runs-attempts/run2/` at `025171d`, 26.74 in `runs-attempts/run3-attempt2/` at `025171d`, "
        "26.83 in `runs-attempts/run6-window1/` at `8ce8f5c`."
    )


def _summary_rows(summary: str) -> dict[str, dict[str, str]]:
    """The summary table's rows by their first cell, each as its cells by column header."""
    lines = [line for line in summary.splitlines() if line.startswith("| ")]
    header = [cell.strip() for cell in lines[0].strip("|").split(" | ")]
    rows = [[cell.strip() for cell in line.strip("|").split(" | ")] for line in lines[1:]]
    return {cells[0]: dict(zip(header, cells, strict=True)) for cells in rows}


def _copy_repeats(tmp_path, change=None):
    """The committed judged runs, copied; ``change(run_dir)`` edits each copy's logs."""
    for source in generate_table.repeat_dirs():
        shutil.copytree(source, tmp_path / source.name)
        if change is not None:
            change(tmp_path / source.name)
    return tmp_path


def _edit_log(run_dir, pattern, edit):
    """Apply ``edit`` to the results of the one log in ``run_dir`` matching ``pattern``."""
    (path,) = sorted(run_dir.glob(pattern))
    log = json.loads(path.read_text())
    edit(log["results"])
    path.write_text(json.dumps(log))


def test_the_summary_block_is_generated_from_the_same_median_as_the_results_table():
    # The opening summary is made from the logs, not typed: each row's engine p50, end-to-end p50 and person AP are
    # the results table's cells for that row, and the engine share is recomputed from the median.
    chosen, _ = generate_table.headline()
    summary = generate_table.build_summary_block()
    for precision in generate_table.measured(chosen):
        cells = [cell.strip() for cell in generate_table._row(chosen, precision).strip("|").split("|")]
        row = _summary_rows(summary)[cells[0]]
        engine, end_to_end, ap = (
            row["Engine p50 (ms)"],
            row["End-to-end p50, evaluation setting (ms)"],
            row["Person AP@[.5:.95], evaluation setting"],
        )
        assert engine == cells[1].split(" / ")[0] and end_to_end == cells[3].split(" / ")[0] and ap == cells[8]
    timing = [chosen[("benchmark", p)]["results"] for p in generate_table.measured(chosen)]
    share = max(t["engine"]["p50_ms"] / t["end_to_end"]["p50_ms"] for t in timing) * 100
    printed = float(
        re.search(
            r"The engine is at most ([0-9.]+)% of a frame's end-to-end p50 at the evaluation setting in the median "
            r"cells\.",
            summary,
        ).group(1)
    )
    # "At most" must hold: the printed bound is never below the real share, and is within one printed step of it.
    assert share <= printed < share + 0.1, (share, printed)
    governors = {
        policy["governor"] for results in timing for policy in results["cpu_clocks"].values() if "governor" in policy
    }
    assert governors == {"schedutil"} and "measurements under the `schedutil` governor" in summary
    assert generate_table.readme_block(generate_table.README.read_text(), generate_table.SUMMARY_MARKERS) == summary


def test_the_int8_fp16_gaps_recompute_from_the_printed_figures():
    # A reader who divides the printed two-decimal p50s gets the printed percentage, for engine and end-to-end alike.
    block = " ".join(generate_table.build_int8_block().split())
    pairs = re.findall(r"p50 is (?:lower|higher) than FP16's, ([0-9.]+) against ([0-9.]+) ms", block)
    gaps = re.findall(r"is wider than their ([0-9.]+)% difference|differs by ([0-9.]+)%|p50 by ([0-9.]+)%", block)
    printed = [float(next(value for value in found if value)) for found in gaps]
    assert len(pairs) == 2 and len(printed) == 2, (pairs, gaps)
    for (first, second), gap in zip(pairs, printed, strict=True):
        a, b = float(first), float(second)
        assert f"{(max(a, b) / min(a, b) - 1) * 100:.1f}" == f"{gap:.1f}", (a, b, gap)


def test_the_summary_names_the_pytorch_wheel_warning_and_each_builds_flags_beside_their_rows(tmp_path):
    # The PyTorch row carries the wheel's unsupported-GPU warning and the INT8 row its builder flags, both read from
    # the logs: a flag list recorded twice over is shown once, in its recorded order.
    warning = (
        "Found GPU0 Board.\n- 8.0 which supports hardware CC >=8.0\nNo wheel built here supports this GPU. Visit x."
    )

    def change(run_dir):
        _edit_log(run_dir, "gpu_check_fp32_*.json", lambda results: results.update(torch_warning=warning))
        flags = ["FP16", "INT8", "TF32", "FP16", "INT8", "TF32"]
        _edit_log(run_dir, "build_int8_*.json", lambda results: results.update(builder_flags=flags))

    rows = _summary_rows(generate_table.build_summary_block(generate_table.RUNS_DIR, _copy_repeats(tmp_path, change)))
    note = "From the logs"
    assert rows["GPU, PyTorch FP32 (PyTorch baseline)"][note] == (
        'PyTorch warned at first CUDA use: "No wheel built here supports this GPU."'
    )
    assert rows["GPU, TensorRT INT8"][note] == "TensorRT builder flags FP16, INT8, TF32"
    assert rows["GPU, TensorRT FP16"][note] == "TensorRT builder flags FP16, TF32"
    assert rows["GPU, TensorRT FP32 (precision baseline)"][note] == "TensorRT builder flags none"
    assert generate_table.builder_flags("FP16,INT8,TF32,FP16,INT8,TF32") == ["FP16", "INT8", "TF32"]
    # The committed summary quotes the committed check's warning, and the INT8 build's flags, as the logs give them.
    chosen = generate_table.headline()[0]
    committed = _summary_rows(generate_table.build_summary_block())
    recorded = chosen[("gpu_check", "fp32")]["results"]["torch_warning"]
    shown = committed["GPU, PyTorch FP32 (PyTorch baseline)"][note]
    assert shown.startswith("PyTorch warned at first CUDA use") and shown.split('"')[1].rstrip(".") in recorded
    flags = list(dict.fromkeys(chosen[("build", "int8")]["results"]["builder_flags"]))
    assert committed["GPU, TensorRT INT8"][note] == f"TensorRT builder flags {', '.join(flags)}"


def test_the_summary_shows_the_deploy_style_end_to_end_p50_beside_the_evaluation_settings(tmp_path):
    # Each row's deploy-style end-to-end p50 is its benchmark_deploy log's median, in the column after the
    # evaluation-setting one; the committed judged runs carry the deploy logs, so the README's first screen shows it.
    def change(run_dir):
        _edit_log(run_dir, "benchmark_deploy_int8_*.json", lambda results: results["end_to_end"].update(p50_ms=12.34))

    summary = generate_table.build_summary_block(generate_table.RUNS_DIR, _copy_repeats(tmp_path, change))
    header = [line for line in summary.splitlines() if line.startswith("| ")][0].strip("|").split(" | ")
    assert (
        header.index("End-to-end p50, deploy-style (ms)") == header.index("End-to-end p50, evaluation setting (ms)") + 1
    )
    assert _summary_rows(summary)["GPU, TensorRT INT8"]["End-to-end p50, deploy-style (ms)"] == "12.3"
    assert "keeping labels 1 at score threshold 0.5; no accuracy is measured at that setting." in summary
    chosen = generate_table.headline()[0]
    committed = _summary_rows(generate_table.build_summary_block())
    for precision in generate_table.measured(chosen):
        row = committed[generate_table._device(chosen[("benchmark", precision)]["results"]["runtime"], precision)]
        deploy = chosen[(generate_table.DEPLOY, precision)]["results"]["end_to_end"]["p50_ms"]
        assert row["End-to-end p50, deploy-style (ms)"] == f"{deploy:.1f}"


def test_the_engine_fps_column_is_labelled_as_derived_from_the_engine_latency_alone():
    # The engine FPS is 1 / the engine's mean latency: the board never ran frames at it, so its column says so.
    header = [cell.strip() for cell in generate_table.HEADER.strip("|").split(" | ")]
    engine = [cell for cell in header if "FPS" in cell and "End-to-end" not in cell]
    assert engine == ["Engine-only bound FPS (1 / engine mean latency)"]
    assert "Engine FPS" not in header
    shown = generate_table.readme_block(generate_table.README.read_text()).splitlines()[0]
    assert shown == generate_table.HEADER and "| Engine-only bound FPS (1 / engine mean latency) |" in shown


@pytest.mark.parametrize(
    ("int8", "overlap"),
    [((14.0, 14.3, 14.1), True), ((10.0, 10.2, 10.1), False)],
)
def test_the_deploy_block_gives_each_precisions_repeat_range_and_says_when_fp16_and_int8_overlap(
    tmp_path, int8, overlap
):
    # Each run's per-repeat deploy p50s are pooled over the judged runs: min-max per precision, and an overlap
    # sentence only when the FP16 and INT8 ranges meet.
    fp16 = {"run6": (14.2, 14.25, 14.22), "run7": (14.1, 14.4, 14.3), "run8": (14.15, 14.35, 14.2)}

    def change(run_dir):
        for precision, values in (("fp16", fp16[run_dir.name]), ("int8", int8)):
            _edit_log(
                run_dir,
                f"benchmark_deploy_{precision}_*.json",
                lambda results, values=values: results.update(end_to_end_p50_ms_per_repeat=list(values)),
            )

    block = generate_table.build_deploy_block(generate_table.RUNS_DIR, _copy_repeats(tmp_path, change))
    assert "- FP16 deploy end-to-end p50 across repeats: 14.10-14.40 ms over 9 repeats of the 3 judged runs." in block
    low, high = min(int8), max(int8)
    assert f"- INT8 deploy end-to-end p50 across repeats: {low:.2f}-{high:.2f} ms over 9 repeats of the 3" in block
    sentence = (
        f"FP16 and INT8 deploy end-to-end p50 ranges overlap (14.10-14.40 ms vs {low:.2f}-{high:.2f} ms), so their "
        "order is not settled by these runs."
    )
    assert (sentence in block) == overlap
    assert ("ranges overlap" in block) == overlap
    # The committed block gives the same lines from the committed logs.
    chosen = generate_table.headline()[0]
    committed = generate_table.build_deploy_block()
    for precision in generate_table.TABLE_PRECISIONS:
        values = chosen[(generate_table.DEPLOY, precision)]["results"]["end_to_end_p50_ms_per_repeat"]
        name = generate_table.DEPLOY_RANGE_NAMES.get(precision, generate_table.PRECISION_NAMES[precision])
        assert f"- {name} deploy end-to-end p50 across repeats: {min(values):.2f}-{max(values):.2f} ms" in committed
    # The PyTorch line names PyTorch, so that beside "TensorRT FP32" it cannot be read as a TensorRT figure.
    assert "- PyTorch FP32 deploy end-to-end p50 across repeats: " in committed
    assert "\n- FP32 deploy end-to-end" not in committed


def test_the_summary_gives_the_postprocess_share_to_one_decimal_rounded_to_nearest(tmp_path):
    # Postprocess p50 over end-to-end p50 of the evaluation-setting benchmark: 1/3 prints 33.3%, not 33.4%, and
    # 2/3 prints 66.7%, not 66.6%.
    def change(run_dir):
        for precision, part in (("fp16", 1.0), ("int8", 2.0)):
            _edit_log(
                run_dir,
                f"benchmark_{precision}_*.json",
                lambda results, part=part: (
                    results["stages"]["postprocess"].update(p50_ms=part),
                    results["end_to_end"].update(p50_ms=3.0),
                ),
            )

    rows = _summary_rows(generate_table.build_summary_block(generate_table.RUNS_DIR, _copy_repeats(tmp_path, change)))
    column = "Postprocess share of end-to-end p50, evaluation setting"
    assert rows["GPU, TensorRT FP16"][column] == "33.3%"
    assert rows["GPU, TensorRT INT8"][column] == "66.7%"
    chosen = generate_table.headline()[0]
    committed = _summary_rows(generate_table.build_summary_block())
    for precision in generate_table.measured(chosen):
        results = chosen[("benchmark", precision)]["results"]
        share = results["stages"]["postprocess"]["p50_ms"] / results["end_to_end"]["p50_ms"] * 100
        assert committed[generate_table._device(results["runtime"], precision)][column] == f"{share:.1f}%"


def test_the_summary_labels_its_ap_and_engine_share_as_at_the_evaluation_setting():
    summary = generate_table.build_summary_block()
    header = [cell.strip() for cell in [line for line in summary.splitlines() if line.startswith("| ")][0].split("|")]
    assert "Person AP@[.5:.95], evaluation setting" in header and "Person AP@[.5:.95]" not in header
    assert re.search(
        r"The engine is at most \d+\.\d% of a frame's end-to-end p50 at the evaluation setting in the median cells\. ",
        summary,
    )


@pytest.mark.parametrize(
    ("fraction", "printed"), [(0.3431, "34.4"), (0.344, "34.4"), (0.34401, "34.5"), (0.0649, "6.5")]
)
def test_the_engine_share_bound_is_rounded_up_so_at_most_holds(fraction, printed):
    # "At most" is printed rounded up, never to nearest: 34.31% prints as 34.4, and an exact 34.4% stays 34.4.
    assert generate_table._ceil_percent(fraction) == printed


def test_the_summary_says_its_one_decimal_cells_can_read_outside_the_two_decimal_ranges():
    # The cells stay at one decimal while the notes give min-max to two, so the committed FP16 engine p50 cell reads
    # 3.8 beside notes of 3.83-3.86: the summary says so, once, before the engine share.
    summary = generate_table.build_summary_block()
    sentence = (
        "The millisecond and watt cells are rounded to one decimal; the ranges in the notes below are given to two, "
        "so a cell can read just outside the range of the runs it is the median of. The engine is at most"
    )
    assert summary.count(sentence) == 1
    assert _summary_rows(summary)["GPU, TensorRT FP16"]["Engine p50 (ms)"] == "3.8"
    results = generate_table.readme_block(generate_table.README.read_text())
    assert "FP16 min-max over the 3 runs: ap 28.00-28.01, ap50 49.48-49.52, engine_p50_ms 3.83-3.86," in results
    assert "These are the 3 judged runs only; other complete runs fall outside some of these ranges (Provenance)." in (
        results
    )
    assert "rounded to one decimal" in generate_table.readme_block(
        generate_table.README.read_text(), generate_table.SUMMARY_MARKERS
    )


def test_the_int8_fp16_text_says_its_percentage_is_from_the_rounded_figures_and_its_counts_are_medians():
    block = generate_table.build_int8_block()
    assert "difference, computed from the rounded figures shown" in block
    assert "the medians of the judged runs' `detections` counts in the eval logs." in block


def test_the_shipped_sampler_pin_is_the_sha256_of_quiet_py_in_the_tree():
    shipped = generate_table.REPO_ROOT / "scripts" / "host" / "quiet.py"
    assert generate_table.SHIPPED_SAMPLER_SHA256 == hashlib.sha256(shipped.read_bytes()).hexdigest()
    assert generate_table.SAMPLER_SHA256S == {generate_table.SYSMON_SHA256, generate_table.SHIPPED_SAMPLER_SHA256}


def test_a_shipped_sampler_file_parses_and_an_unknown_sampler_is_refused(tmp_path):
    line = "SYS 2026-11-22T09:00:00Z mem_available_kb=6000000 swap_used_kb=0 pswpin=1 pswpout=2 cpu-thermal_mc=50000"
    shipped = tmp_path / "run9" / "sysmon" / "r9-bench_fp16.txt"
    shipped.parent.mkdir(parents=True)
    shipped.write_text(f"SYSMON sha256={generate_table.SHIPPED_SAMPLER_SHA256} interval_s=1.0\n{line}\n")
    assert generate_table._samples(shipped)[0]["mem_available_kb"] == "6000000"
    unknown = tmp_path / "run9" / "sysmon" / "r9-bench_int8.txt"
    unknown.write_text(f"SYSMON sha256={'0' * 64} interval_s=1\n{line}\n")
    with pytest.raises(generate_table.TableError, match="does not name the recorded sampler"):
        generate_table._samples(unknown)


def test_each_stage_cell_is_the_median_of_that_stage_over_the_judged_logs():
    import statistics

    import judged_logs

    block = generate_table.readme_block(generate_table.README.read_text(), generate_table.STAGES_MARKERS)
    tables = block.split("The `")[1:]
    assert [table.split("`", 1)[0] for table in tables] == ["benchmark", generate_table.DEPLOY]
    for table, kind in zip(tables, ["benchmark", generate_table.DEPLOY], strict=True):
        rows = [line for line in table.splitlines() if line.startswith("| GPU, ")]
        assert len(rows) == len(generate_table.TABLE_PRECISIONS)
        for row, precision in zip(rows, generate_table.TABLE_PRECISIONS, strict=True):
            logs = judged_logs.judged_stage_logs(kind, precision)
            assert len(logs) == 3
            want = [
                statistics.median(log["stages"][stage]["p50_ms"] for log in logs) for stage in generate_table.STAGES
            ]
            want.append(statistics.median(log["end_to_end"]["p50_ms"] for log in logs))
            assert row.split(" | ")[1:] == [f"{value:.2f}" for value in want[:-1]] + [f"{want[-1]:.2f} |"], row


def test_the_stage_block_gives_the_shared_stages_ranges_across_the_two_kinds():
    import judged_logs

    block = generate_table.build_stage_block(generate_table.RUNS_DIR, None)
    for stage in ("decode", "preprocess"):
        ranges = []
        values = {}
        for kind in ("benchmark", generate_table.DEPLOY):
            values[kind] = [
                log["stages"][stage]["p50_ms"]
                for precision in generate_table.TABLE_PRECISIONS
                for log in judged_logs.judged_stage_logs(kind, precision)
            ]
            ranges.append(f"{min(values[kind]):.2f}-{max(values[kind]):.2f}")
        assert min(values["benchmark"]) > max(values[generate_table.DEPLOY]), stage
        assert f"{stage} p50 {ranges[0]} ms against {ranges[1]} ms" in block
    assert "so stage times are not summed across the two kinds." in block


def test_a_changed_stage_cell_makes_the_readme_differ_from_the_logs():
    text = generate_table.README.read_text()
    block = generate_table.readme_block(text, generate_table.STAGES_MARKERS)
    row = next(line for line in block.splitlines() if line.startswith("| GPU, TensorRT FP16 |"))
    cells = row.split(" | ")
    cells[1] = f"{float(cells[1]) + 0.01:.2f}"
    assert generate_table.readme_matches(text)
    assert not generate_table.readme_matches(text.replace(row, " | ".join(cells), 1))


def test_a_pass_without_its_try_line_is_not_quieted(tmp_path):
    # Drop the try line of the first gate only: its PASS then stands alone and must not count.
    lines = QUIET_PASSED.splitlines(keepends=True)
    gate = lines[0].split()[1]
    _copy_runs(generate_table.RUNS_DIR, tmp_path / "run1")
    (tmp_path / "run1" / "quiet.txt").write_text("".join(lines[1:]))
    with pytest.raises(generate_table.TableError, match=f"not quieted, a QUIET PASS has no try line for {gate}"):
        generate_table.build_repeat_block(generate_table.RUNS_DIR, tmp_path)


def test_a_sampler_file_with_one_row_gives_no_swap_out_figure(tmp_path):
    _copy_runs(generate_table.RUNS_DIR, tmp_path / "run3")
    (tmp_path / "run3" / "quiet.txt").write_text(QUIET_PASSED)
    _sysmon(tmp_path / "run3")
    for path in (tmp_path / "run3" / "sysmon").glob("*.txt"):
        path.write_text("".join(path.read_text().splitlines(keepends=True)[:2]))
    record = generate_table.system_record(tmp_path / "run3")
    assert {entry["samples"] for entry in record.values()} == {1}
    assert {entry["pswpout_delta"] for entry in record.values()} == {None}
    assert not generate_table._swap_clean(record, list(record))


def test_two_rows_still_give_the_swap_out_delta(tmp_path):
    _copy_runs(generate_table.RUNS_DIR, tmp_path / "run3")
    _sysmon(tmp_path / "run3", pswpout=(100, 103))
    record = generate_table.system_record(tmp_path / "run3")
    assert {entry["pswpout_delta"] for entry in record.values()} == {3}


def test_an_optional_field_in_only_some_runs_leaves_the_common_medians():
    medians = generate_table._median([{"ap": 0.30, "stages": {"decode": 1.0}}, {"ap": 0.32}, {"ap": 0.31}])
    assert medians == {"ap": 0.31}
    assert generate_table._median([{"ap": 0.30}, {"ap": 0.32}]) == {"ap": 0.31}


def test_a_judged_run_missing_a_required_result_field_stops_the_build():
    with pytest.raises(generate_table.TableError, match="disagree on which results fields they record: ap"):
        generate_table._median([{"ap": 0.30, "ap50": 0.50}, {"ap50": 0.51}, {"ap": 0.31, "ap50": 0.52}])
    # A nested dict whose keys differ, such as a clock histogram, stays "varies", as before.
    assert generate_table._median([{"counts": {"1": 2}}, {"counts": {"3": 4}}]) == {"counts": "varies"}


def test_a_judged_run_missing_ap_stops_the_table(tmp_path):
    runs = []
    for name in ("run1", "run2", "run3"):
        _copy_runs(generate_table.RUNS_DIR, tmp_path / name)
        runs.append(generate_table.select(generate_table.load_logs(tmp_path / name)))
    del runs[1][("eval", "fp16")]["results"]["ap"]
    with pytest.raises(generate_table.TableError, match="fields they record: ap"):
        generate_table.median_chosen(runs)
