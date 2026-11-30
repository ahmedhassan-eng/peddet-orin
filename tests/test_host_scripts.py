# SPDX-License-Identifier: Apache-2.0
"""scripts/host/quiet.py (the QUIET gate and sampler) and scripts/host/host_setup.py (the root setup), on CPU,
with every host file, systemctl call and command replaced by a stand-in."""

import importlib.util
import os
import sys
from pathlib import Path

import pytest

HOST = Path(__file__).resolve().parents[1] / "scripts" / "host"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, HOST / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


quiet = _load("quiet")
host_setup = _load("host_setup")


def _host(tmp_path, available=6_000_000, swap_free=1024, pswpout=7):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemAvailable: {available} kB\nSwapTotal: 1024 kB\nSwapFree: {swap_free} kB\n")
    vmstat = tmp_path / "vmstat"
    vmstat.write_text(f"pswpin 3\npswpout {pswpout}\n")
    thermal = tmp_path / "thermal"
    for number, (kind, temp) in enumerate([("cpu-thermal", "51000"), ("dead", "x"), ("gpu-thermal", "52000")]):
        zone = thermal / f"thermal_zone{number}"
        zone.mkdir(parents=True)
        (zone / "type").write_text(kind + "\n")
        (zone / "temp").write_text(temp + "\n")
    return meminfo, vmstat, thermal


def test_the_sampler_writes_numbers_only_from_every_zone_that_reads(tmp_path):
    meminfo, vmstat, thermal = _host(tmp_path)
    zones = quiet.zones(thermal)
    assert [name for name, _ in zones] == ["cpu-thermal", "gpu-thermal"]
    line = quiet.sample(meminfo, vmstat, zones)
    values = quiet.values(line)
    assert line.startswith("SYS ") and values["mem_available_kb"] == "6000000" and values["swap_used_kb"] == "0"
    assert values["pswpout"] == "7" and values["cpu-thermal_mc"] == "51000" and values["gpu-thermal_mc"] == "52000"


def test_a_units_file_is_parsed_and_a_bad_line_is_refused(tmp_path):
    units = tmp_path / "units"
    units.write_text("watch x-*.timer\nallow x-kept.timer  # kept\nbusy x-job*.service\nscope x-work*.scope 5000\n")
    rules = quiet.read_rules(units)
    assert (rules.watch, rules.allow, rules.busy, rules.scopes) == (
        ["x-*.timer"],
        ["x-kept.timer"],
        ["x-job*.service"],
        [("x-work*.scope", 5000)],
    )
    units.write_text("watch\n")
    with pytest.raises(ValueError, match="line 1"):
        quiet.read_rules(units)


def _terms(**changed):
    terms = {
        "held_active": 0,
        "allowed_timers": 1,
        "scopes_over": 0,
        "busy_services": 0,
        "load1": "0.20",
        "swap_used_kb": "0",
        "pswpout_delta": "0",
        "mem_available_kb": "6000000",
        "temps": {"cpu-thermal_mc": "51000"},
    }
    return {**terms, **changed}


@pytest.mark.parametrize(
    ("changed", "term"),
    [
        ({"held_active": 1}, "held_active"),
        ({"scopes_over": 1}, "scopes_over"),
        ({"busy_services": 2}, "busy_services"),
        ({"swap_used_kb": "256"}, "swap_used"),
        ({"pswpout_delta": "11"}, "pswpout"),
        ({"mem_available_kb": "5000000"}, "mem_available"),
        ({"load1": "1.00"}, "load1"),
    ],
)
def test_each_gate_term_fails_alone(changed, term):
    assert quiet.judge(_terms(), 5_859_375, 1.0) == []
    assert quiet.judge(_terms(**changed), 5_859_375, 1.0) == [term]


def test_one_try_counts_held_allowed_scopes_and_busy_units_and_the_swap_out_delta():
    rules = quiet.Rules(watch=["x-*"], allow=["x-kept.timer"], busy=["x-job*"], scopes=[("x-work*", 5000)])
    active = {"active": {("x-*",): ["x-kept.timer", "x-other.timer"], ("x-job*",): ["x-job.service"]}}

    def units(patterns, state):
        if state == "running":
            return ["x-work-1.scope"]
        return active["active"].get(tuple(patterns), [])

    cpu = iter([0, 6_000_000_000])
    lines = iter(["SYS t pswpout=5 swap_used_kb=0", "SYS t mem_available_kb=6000000 swap_used_kb=0 pswpout=9"])
    terms = quiet.one_try(
        rules, 0, units=units, cpu_ns=lambda unit: next(cpu), take=lambda: next(lines), load1=lambda: "0.10"
    )
    assert (terms["held_active"], terms["allowed_timers"], terms["scopes_over"], terms["busy_services"]) == (1, 1, 1, 1)
    assert terms["pswpout_delta"] == "4" and terms["mem_available_kb"] == "6000000"


def test_the_gate_writes_counts_only_and_passes_or_fails(tmp_path):
    quiet_file = tmp_path / "quiet.txt"
    tries = iter([_terms(load1="1.50"), _terms()])
    assert quiet.gate("start", quiet.Rules(), quiet_file, 0, 3, 5_859_375, 1.0, measure=lambda r, s: next(tries)) == 0
    lines = quiet_file.read_text().splitlines()
    assert lines[0].startswith("QUIET start try=1 held_active=0 allowed_timers=1") and "fail=load1" in lines[0]
    assert "fail=none" in lines[1] and lines[2] == "QUIET start PASS"
    again = tmp_path / "again.txt"
    assert quiet.gate("b", quiet.Rules(), again, 0, 2, 5_859_375, 1.0, measure=lambda r, s: _terms(held_active=1)) == 1
    assert again.read_text().splitlines()[-1] == "QUIET b FAIL terms=held_active"


def test_the_gates_dry_plan_names_counts_not_units(tmp_path, capsys):
    units = tmp_path / "units"
    units.write_text("watch secret-unit.timer\nallow secret-beat.timer\n")
    assert quiet.main(["gate", "start", str(units), str(tmp_path / "q.txt"), "--dry"]) == 0
    out = capsys.readouterr().out
    assert "watch=1 allow=1" in out and "secret" not in out and not (tmp_path / "q.txt").exists()


def test_the_setup_reads_exact_unit_names_only():
    assert host_setup.read_units("stop x-job.timer\nstop docker.service  # the container runtime\n") == [
        "x-job.timer",
        "docker.service",
    ]
    for bad in ("stop x-*.timer", "start x.service", "stop x.service; reboot", "stop"):
        with pytest.raises(ValueError, match="line 1"):
            host_setup.read_units(bad + "\n")


def _units_dir(tmp_path):
    directory = tmp_path / "root-units"
    directory.mkdir(mode=0o755)
    directory.chmod(0o755)
    units = directory / "units"
    units.write_text("stop x.service\n")
    units.chmod(0o644)
    return directory, units


def test_root_reads_a_units_file_it_can_trust(tmp_path):
    _, units = _units_dir(tmp_path)
    assert host_setup.read_trusted(units, owner=os.getuid()) == "stop x.service\n"


def test_root_refuses_a_units_file_it_should_not_trust(tmp_path):
    directory, units = _units_dir(tmp_path)
    # A file this test user owns is not root's, so root refuses it. Run as root, the file is given to another user
    # first, so the refusal is tested there too.
    if os.getuid() == 0:
        os.chown(units, 65534, 65534)
    with pytest.raises(ValueError, match="not owned by root"):
        host_setup.read_trusted(units)
    if os.getuid() == 0:
        os.chown(units, 0, 0)  # the later arms test the mode, so the file is root's again
    link = directory / "link"
    link.symlink_to(units)
    with pytest.raises(ValueError, match="cannot be opened safely"):
        host_setup.read_trusted(link, owner=os.getuid())
    fifo = directory / "fifo"
    os.mkfifo(fifo)
    with pytest.raises(ValueError, match="not a regular file"):
        host_setup.read_trusted(fifo, owner=os.getuid())
    big = directory / "big"
    big.write_text("# x\n" * (host_setup.MAX_UNITS_BYTES // 4 + 1))
    big.chmod(0o644)
    with pytest.raises(ValueError, match="is over 65536 bytes"):
        host_setup.read_trusted(big, owner=os.getuid())
    units.chmod(0o664)
    with pytest.raises(ValueError, match="the units file is writable"):
        host_setup.read_trusted(units, owner=os.getuid())
    units.chmod(0o644)
    directory.chmod(0o775)
    with pytest.raises(ValueError, match="directory is writable"):
        host_setup.read_trusted(units, owner=os.getuid())
    directory.chmod(0o755)


def _host_files(tmp_path, available=6_000_000, swap_total=1_048_576, swap_free=1_048_576, entries=1, after=0):
    """Stand-in meminfo, swaps and swappiness files; ``after`` is the swap entries left once swapoff has run."""
    meminfo = tmp_path / "meminfo"
    meminfo.write_text(f"MemAvailable: {available} kB\nSwapTotal: {swap_total} kB\nSwapFree: {swap_free} kB\n")
    swaps = tmp_path / "swaps"
    header = "Filename\tType\tSize\tUsed\tPriority\n"
    swaps.write_text(header + "".join(f"zram{n}\tpartition\t1048576\t0\t5\n" for n in range(entries)))
    swappiness = tmp_path / "swappiness"
    swappiness.write_text("30\n")

    def run(command, timeout=None, commands=[]):  # noqa: B006 - one list per test, read back by the test
        commands.append((command, timeout))
        if command[0] == "swapoff":
            swaps.write_text(header + "".join(f"zram{n}\tpartition\t1048576\t0\t5\n" for n in range(after)))
        return 0

    return meminfo, swaps, swappiness, run


def test_the_setup_runs_only_as_root_except_dry_and_prints_counts_only(tmp_path, capsys):
    text = "stop secret-a.service\nstop secret-b.timer\n"
    units = tmp_path / "units"
    read = lambda path: text  # noqa: E731
    assert host_setup.main(["stop", str(units), "--dry"], is_root=lambda: False, read=read) == 0
    assert "SETUP-PLAN stop units=2 swap=off swappiness=1" in capsys.readouterr().out
    assert host_setup.main(["stop", str(units)], is_root=lambda: False, read=read) == 2
    with pytest.raises(SystemExit):
        host_setup.main(["start", str(units), "--dry"], is_root=lambda: True, read=read)
    assert "start needs --swappiness-after" in capsys.readouterr().err
    meminfo, swaps, swappiness, run = _host_files(tmp_path)
    commands = []
    counts = host_setup.apply(
        "stop",
        ["secret-a.service", "secret-b.timer"],
        60,
        run=lambda command, timeout=None: run(command, timeout, commands),
        swappiness=swappiness,
        meminfo=meminfo,
        swaps=swaps,
    )
    assert commands == [
        (["systemctl", "stop", "secret-a.service"], None),
        (["systemctl", "stop", "secret-b.timer"], None),
        (["swapoff", "-a"], host_setup.SWAPOFF_TIMEOUT_S),
    ]
    assert swappiness.read_text() == "1\n"
    line = host_setup.record_line("stop", counts)
    assert line.startswith("SETUP stop units=2 done=2 failed=0 swap=off swappiness=1 found_swappiness=30")
    assert "mem_available_kb=6000000 swap_used_kb=0 margin_kb=1048576 swap_entries=0" in line
    assert "secret" not in line


def test_the_setup_refuses_and_changes_nothing_when_memory_cannot_take_the_swap(tmp_path):
    # 1500000 kB available, 600000 kB of swap in use: 1500000 is not above 600000 + 1048576.
    meminfo, swaps, swappiness, run = _host_files(tmp_path, available=1_500_000, swap_free=448_576)
    commands = []
    counts = host_setup.apply(
        "stop",
        ["x.service"],
        60,
        run=lambda c, timeout=None: run(c, timeout, commands),
        swappiness=swappiness,
        meminfo=meminfo,
        swaps=swaps,
    )
    assert counts["swap"] == "refused" and commands == [] and swappiness.read_text() == "30\n"
    assert "swap=refused" in host_setup.record_line("stop", counts)
    # The same host passes with a smaller margin.
    counts = host_setup.apply(
        "stop",
        ["x.service"],
        60,
        run=lambda c, timeout=None: run(c, timeout, commands),
        swappiness=swappiness,
        meminfo=meminfo,
        swaps=swaps,
        margin_kb=800_000,
    )
    assert counts["swap"] == "off"


def test_a_swapoff_past_its_bound_is_a_timeout_and_a_left_entry_is_named(tmp_path):
    meminfo, swaps, swappiness, run = _host_files(tmp_path)
    counts = host_setup.apply(
        "stop",
        [],
        60,
        run=lambda c, timeout=None: None if c[0] == "swapoff" else 0,
        swappiness=swappiness,
        meminfo=meminfo,
        swaps=swaps,
    )
    assert counts["swap"] == "timeout" and counts["swap_entries"] == 1
    meminfo, swaps, swappiness, run = _host_files(tmp_path, after=1)
    counts = host_setup.apply(
        "stop",
        [],
        60,
        run=lambda c, timeout=None: run(c, timeout, []),
        swappiness=swappiness,
        meminfo=meminfo,
        swaps=swaps,
    )
    assert counts["swap"] == "entries-left" and counts["swap_entries"] == 1


def test_the_real_run_helper_reports_a_timeout_as_none():
    assert host_setup._run(["sleep", "5"], timeout=0.2) is None
    assert host_setup._run(["true"]) == 0


def test_the_setup_writes_no_file(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    meminfo, swaps, swappiness, run = _host_files(tmp_path)
    defaults = list(host_setup.apply.__defaults__)
    defaults[1:4] = [swappiness, meminfo, swaps]
    monkeypatch.setattr(host_setup.apply, "__defaults__", tuple(defaults))
    before = sorted(path.name for path in tmp_path.iterdir())
    code = host_setup.main(
        ["start", "units", "--swappiness-after", "30"],
        is_root=lambda: True,
        read=lambda path: "stop x.service\n",
        run=lambda command, timeout=None: 0,
    )
    assert code == 0 and sorted(path.name for path in tmp_path.iterdir()) == before
    assert capsys.readouterr().out.startswith("SETUP start units=1 done=1 failed=0 swap=on swappiness=30")


def test_the_gate_and_sampler_refuse_to_run_as_root(tmp_path, capsys):
    for argv in (["once"], ["sample", str(tmp_path / "s.txt")], ["gate", "n", "u", str(tmp_path / "q.txt"), "--dry"]):
        assert quiet.main(argv, is_root=lambda: True) == 2
    assert "refusing to run as root" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_a_failed_systemctl_call_fails_the_gate_instead_of_passing_it(tmp_path, monkeypatch):
    class Done:
        returncode, stdout = 1, ""

    monkeypatch.setattr(quiet.subprocess, "run", lambda *arguments, **options: Done())
    with pytest.raises(quiet.SystemctlFailed):
        quiet._units(["x-*"], "active")

    def measure(rules, settle_s):
        raise quiet.SystemctlFailed(1)

    quiet_file = tmp_path / "quiet.txt"
    assert quiet.gate("start", quiet.Rules(watch=["x-*"]), quiet_file, 0, 3, 5_859_375, 1.0, measure=measure) == 1
    assert quiet_file.read_text() == "QUIET start FAIL systemctl rc=1\n"


def test_a_stop_whose_swapoff_times_out_keeps_the_swappiness_it_found(tmp_path):
    meminfo, swaps, swappiness, run = _host_files(tmp_path)
    counts = host_setup.apply(
        "stop",
        [],
        60,
        run=lambda c, timeout=None: None if c[0] == "swapoff" else 0,
        swappiness=swappiness,
        meminfo=meminfo,
        swaps=swaps,
    )
    assert counts["swap"] == "timeout" and swappiness.read_text() == "30\n"
    assert counts["swappiness"] == "30" and counts["found_swappiness"] == "30"
    # A retry that succeeds still reports the value first found, and only then sets 1.
    counts = host_setup.apply(
        "stop",
        [],
        60,
        run=lambda c, timeout=None: run(c, timeout, []),
        swappiness=swappiness,
        meminfo=meminfo,
        swaps=swaps,
    )
    assert counts["swap"] == "off" and counts["found_swappiness"] == "30" and swappiness.read_text() == "1\n"


@pytest.mark.parametrize(
    "arguments",
    [
        ["stop", "units", "--margin-kb", "-1"],
        ["start", "units", "--swappiness-after", "-1"],
        ["start", "units", "--swappiness-after", "201"],
    ],
)
def test_a_negative_margin_or_an_out_of_range_swappiness_is_refused_before_anything_runs(arguments, tmp_path):
    read_calls = []
    with pytest.raises(SystemExit) as stopped:
        host_setup.main(
            [arguments[0], str(tmp_path / arguments[1]), *arguments[2:]],
            is_root=lambda: True,
            read=lambda path: read_calls.append(path) or "",
            run=lambda c, timeout=None: pytest.fail(f"ran {c}"),
        )
    assert stopped.value.code == 2 and read_calls == []


def test_a_zero_margin_and_the_kernel_range_ends_are_accepted(tmp_path, capsys):
    read = lambda path: "stop x.service\n"  # noqa: E731
    assert host_setup.main(["stop", str(tmp_path / "u"), "--margin-kb", "0", "--dry"], read=read) == 0
    for value in ("0", "200"):
        assert host_setup.main(["start", str(tmp_path / "u"), "--swappiness-after", value, "--dry"], read=read) == 0


def test_a_budgeted_scope_that_exits_during_the_settle_counts_as_over():
    rules = quiet.Rules(scopes=[("x-work*", 5000)])
    calls = []

    def units(patterns, state):
        if state == "running":
            calls.append(patterns)
            return ["x-work-1.scope"] if len(calls) == 1 else []
        return []

    lines = iter(["SYS t pswpout=5 swap_used_kb=0", "SYS t mem_available_kb=6000000 swap_used_kb=0 pswpout=5"])
    terms = quiet.one_try(rules, 0, units=units, cpu_ns=lambda unit: 0, take=lambda: next(lines), load1=lambda: "0.1")
    assert terms["scopes_over"] == 1


def test_a_scope_running_at_both_ends_within_budget_is_not_over():
    rules = quiet.Rules(scopes=[("x-work*", 5000)])
    cpu = iter([0, 1_000_000_000])
    lines = iter(["SYS t pswpout=5 swap_used_kb=0", "SYS t mem_available_kb=6000000 swap_used_kb=0 pswpout=5"])
    terms = quiet.one_try(
        rules,
        0,
        units=lambda patterns, state: ["x-work-1.scope"] if state == "running" else [],
        cpu_ns=lambda unit: next(cpu),
        take=lambda: next(lines),
        load1=lambda: "0.1",
    )
    assert terms["scopes_over"] == 0


def test_the_sampler_refuses_a_file_that_is_not_empty(tmp_path, capsys, monkeypatch):
    # A sampler that wrote anyway would loop: its first sleep stops the test instead.
    monkeypatch.setattr(
        quiet.time, "sleep", lambda seconds: pytest.fail("the sampler wrote to a file that was not empty")
    )
    old = tmp_path / "bench.txt"
    old.write_text("SYSMON sha256=x interval_s=1\nSYS t pswpout=1\n")
    with pytest.raises(ValueError, match="not empty"):
        quiet.run_sampler(old, 1.0)
    assert old.read_text() == "SYSMON sha256=x interval_s=1\nSYS t pswpout=1\n"
    assert quiet.main(["sample", str(old)], is_root=lambda: False) == 2
    assert "not empty" in capsys.readouterr().err
