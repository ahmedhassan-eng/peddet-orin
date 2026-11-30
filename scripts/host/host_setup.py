# SPDX-License-Identifier: Apache-2.0
"""Quiet a host for a measurement window, and start its units again after: a generic root setup, written after
the judged runs.

No committed record comes from a run of this script: the judged runs' host was set up by a root block that is not
published.

Usage (as root):
  python scripts/host/host_setup.py stop  <units file> [--margin-kb K] [--swapoff-timeout-s S] [--dry]
  python scripts/host/host_setup.py start <units file> --swappiness-after N [--dry]

``stop`` first checks that available memory exceeds the swap in use by ``--margin-kb`` (default 1048576, 1 GiB),
and if it does not, it refuses and changes nothing (``swap=refused``). Otherwise it stops every unit the units file
names, turns swap off under a ``--swapoff-timeout-s`` bound (default 900 s; ``swap=timeout`` if it runs over), reads
back that no swap entry is left (``swap=entries-left`` if one is) and, only when swap is off, sets vm.swappiness to 1,
so a failed stop leaves the value it found and a retry still reports it. ``start`` starts the same units again,
turns swap on and sets vm.swappiness to ``--swappiness-after``, which is required: give it the value ``stop`` found.
A negative ``--margin-kb`` and a ``--swappiness-after`` outside 0-200 are refused before anything runs. Each prints
one line to stdout, with counts only and no unit names, and writes no file:

  SETUP stop units=<n> done=<n> failed=<n> swap=off swappiness=1 found_swappiness=<n> mem_available_kb=<n>
    swap_used_kb=<n> margin_kb=<n> swap_entries=<n> <UTC>

``--dry`` prints the plan, also as counts, runs nothing, and needs no root.

The units file stays outside the repository. Because root reads it, the script opens it once, without following a
link and without blocking, and checks the open file itself: a regular file, owned by root, writable by root only,
at most 64 KiB; and it checks, by path, that the file's directory is owned by root and writable by root only. So, while
every directory above that one is root's too (only the file's own directory is checked), an unprivileged user can
neither change what root stops nor swap the file between the check and the read. The checkout's
user can still change this script itself, so root runs a root-owned copy of it, not the checkout's file. One rule per
line, # comments:
  stop <unit>      an exact systemd unit name, such as name.service or name.timer; no patterns
"""

from __future__ import annotations

import argparse
import os
import re
import stat
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.sep)
SWAPPINESS = ROOT / "proc" / "sys" / "vm" / "swappiness"
# The kernel's range for vm.swappiness.
SWAPPINESS_MAX = 200
MEMINFO = ROOT / "proc" / "meminfo"
SWAPS = ROOT / "proc" / "swaps"
MARGIN_KB = 1048576
SWAPOFF_TIMEOUT_S = 900
UNIT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9@._:-]*\.(service|timer|path|socket|target)")
STAMP = "%Y-%m-%dT%H:%M:%SZ"


MAX_UNITS_BYTES = 64 * 1024


def _trusted(info: os.stat_result, what: str, owner: int) -> None:
    if info.st_uid != owner:
        raise ValueError(f"{what} is not owned by root")
    if info.st_mode & (stat.S_IWGRP | stat.S_IWOTH):
        raise ValueError(f"{what} is writable by its group or by others")


def read_trusted(path: Path, owner: int = 0) -> str:
    """The units file's text, from one open checked on its descriptor; refuse a file root should not trust.

    The open follows no link and does not block, so a symlink or a FIFO is refused at once; the checks read the open
    file, so a file swapped in after them is never read. ``owner`` is root's uid except in tests.
    """
    parent = os.stat(Path(path).parent)
    _trusted(parent, "the units file's directory", owner)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC)
    except OSError as error:
        raise ValueError(f"the units file cannot be opened safely: {error.strerror}") from None
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("the units file is not a regular file")
        _trusted(info, "the units file", owner)
        if info.st_size > MAX_UNITS_BYTES:
            raise ValueError(f"the units file is over {MAX_UNITS_BYTES} bytes")
        data = os.read(fd, MAX_UNITS_BYTES + 1)
    finally:
        os.close(fd)
    if len(data) > MAX_UNITS_BYTES:
        raise ValueError(f"the units file grew past {MAX_UNITS_BYTES} bytes while it was read")
    return data.decode()


def read_units(text: str) -> list[str]:
    """The exact unit names a units file's text stops; a malformed line or name raises ValueError naming its line."""
    names = []
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        words = line.split()
        if len(words) != 2 or words[0] != "stop" or not UNIT_NAME.fullmatch(words[1]):
            raise ValueError(f"units file line {number}: not a stop rule with an exact unit name")
        names.append(words[1])
    return names


def _run(command: list[str], timeout: float | None = None) -> int | None:
    """A command's exit code, or None when it runs past ``timeout`` seconds (it is then killed)."""
    try:
        return subprocess.run(command, capture_output=True, check=False, timeout=timeout).returncode
    except subprocess.TimeoutExpired:
        return None


def _kb(text: str, key: str) -> int | None:
    for line in text.splitlines():
        parts = line.split()
        if len(parts) > 1 and parts[0] == key and parts[1].isdigit():
            return int(parts[1])
    return None


def memory(meminfo: Path = MEMINFO) -> tuple[int | None, int | None]:
    """Available memory and swap in use, in kB, from meminfo; None for a value it does not hold."""
    text = Path(meminfo).read_text()
    available, total, free = _kb(text, "MemAvailable:"), _kb(text, "SwapTotal:"), _kb(text, "SwapFree:")
    used = total - free if total is not None and free is not None else None
    return available, used


def swap_entries(swaps: Path = SWAPS) -> int:
    """The swap areas still in use: the lines of the swaps file after its header."""
    return max(0, len([line for line in Path(swaps).read_text().splitlines() if line.strip()]) - 1)


def apply(
    action: str,
    units: list[str],
    swappiness_after: int,
    run=_run,
    swappiness: Path = SWAPPINESS,
    meminfo: Path = MEMINFO,
    swaps: Path = SWAPS,
    margin_kb: int = MARGIN_KB,
    swapoff_timeout_s: float = SWAPOFF_TIMEOUT_S,
) -> dict:
    """Stop or start the units and set swap; return the counts the record line holds."""
    found = swappiness.read_text().strip()
    available, used = memory(meminfo)
    counts = {
        "units": len(units),
        "done": 0,
        "failed": 0,
        "swappiness": found if found.isdigit() else "NA",
        "found_swappiness": found if found.isdigit() else "NA",
        "mem_available_kb": "NA" if available is None else available,
        "swap_used_kb": "NA" if used is None else used,
        "margin_kb": margin_kb,
        "swap_entries": "NA",
    }
    if action == "stop" and (available is None or used is None or not available > used + margin_kb):
        # Turning swap off would have to move the pages in use into less free memory than the margin: refuse first.
        return {**counts, "swap": "refused"}
    verb = "stop" if action == "stop" else "start"
    done = sum(run(["systemctl", verb, unit]) == 0 for unit in units)
    counts.update(done=done, failed=len(units) - done)
    if action == "stop":
        rc = run(["swapoff", "-a"], timeout=swapoff_timeout_s)
        entries = swap_entries(swaps)
        counts["swap_entries"] = entries
        swap = "timeout" if rc is None else "unchanged" if rc != 0 else "entries-left" if entries else "off"
        if swap != "off":
            # Swap is not off: keep the value found, so a retry reports it and start can restore it.
            return {**counts, "swap": swap}
    else:
        swap = "on" if run(["swapon", "-a"]) == 0 else "unchanged"
    value = 1 if action == "stop" else swappiness_after
    swappiness.write_text(f"{value}\n")
    return {**counts, "swap": swap, "swappiness": value}


def record_line(action: str, counts: dict) -> str:
    return (
        f"SETUP {action} units={counts['units']} done={counts['done']} failed={counts['failed']} "
        f"swap={counts['swap']} swappiness={counts['swappiness']} found_swappiness={counts['found_swappiness']} "
        f"mem_available_kb={counts['mem_available_kb']} swap_used_kb={counts['swap_used_kb']} "
        f"margin_kb={counts['margin_kb']} swap_entries={counts['swap_entries']} {time.strftime(STAMP, time.gmtime())}"
    )


def main(argv: list[str] | None = None, is_root=lambda: os.geteuid() == 0, read=read_trusted, run=_run) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("stop", "start"))
    parser.add_argument("units_file", type=Path)
    parser.add_argument("--swappiness-after", type=int, help="required for start: the value stop found")
    parser.add_argument(
        "--margin-kb", type=int, default=MARGIN_KB, help="stop: MemAvailable must exceed swap used by this"
    )
    parser.add_argument("--swapoff-timeout-s", type=float, default=SWAPOFF_TIMEOUT_S, help="stop: the bound on swapoff")
    parser.add_argument("--dry", action="store_true", help="print the plan as counts; run nothing")
    args = parser.parse_args(argv)
    if args.action == "start" and args.swappiness_after is None:
        parser.error("start needs --swappiness-after, the value stop found")
    if args.margin_kb < 0:
        parser.error("--margin-kb must be 0 or more")
    if args.swappiness_after is not None and not 0 <= args.swappiness_after <= SWAPPINESS_MAX:
        parser.error(f"--swappiness-after must be 0 to {SWAPPINESS_MAX}")
    try:
        # Also in --dry, so a dry pass checks the real file as root would.
        units = read_units(read(args.units_file))
    except (OSError, ValueError) as error:
        print(f"setup: error: {error}", file=sys.stderr)
        return 2
    if args.dry:
        swap = "off" if args.action == "stop" else "on"
        value = 1 if args.action == "stop" else args.swappiness_after
        print(f"SETUP-PLAN {args.action} units={len(units)} swap={swap} swappiness={value}")
        return 0
    if not is_root():
        print("setup: error: run as root, or with --dry", file=sys.stderr)
        return 2
    counts = apply(
        args.action,
        units,
        args.swappiness_after,
        run=run,
        margin_kb=args.margin_kb,
        swapoff_timeout_s=args.swapoff_timeout_s,
    )
    print(record_line(args.action, counts))
    return 0 if counts["failed"] == 0 and counts["swap"] in ("off", "on") else 1


if __name__ == "__main__":
    sys.exit(main())
