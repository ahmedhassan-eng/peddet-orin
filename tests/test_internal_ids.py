# SPDX-License-Identifier: Apache-2.0
"""No tracked file cites an identifier that resolves only in notes outside this repository.

Such an identifier points at nothing a reader can open. The patterns are in the code below. Commit messages are
scanned too. The planted ids below are built from parts, so this file does not match itself.
"""

import hashlib
import re
import subprocess
from pathlib import Path

import pytest

from strict_skips import checkout_skip_reason

REPO_ROOT = Path(__file__).resolve().parents[1]
CHECKOUT_SKIP = checkout_skip_reason(REPO_ROOT)
needs_checkout = pytest.mark.skipif(CHECKOUT_SKIP is not None, reason=CHECKOUT_SKIP or "")
ROLE = "[A-Z]"
FINDING = "[FXRm][0-9]{1,2}"
INTERNAL_ID = re.compile(
    rf"\b{ROLE}-(?:{ROLE}-)?[0-9]{{4}}\b"
    rf"|\({FINDING}(?:,\s*{FINDING})*\)"
    r"|\b[ABCD]-[BMmn][0-9]{1,2}\b"
    r"|\(items? [0-9]"
    r"|\b[Rr]eview [0-9]+,? F[0-9]{1,2}\b"
)
HISTORY_SKIP = checkout_skip_reason(REPO_ROOT, history=True)
needs_history = pytest.mark.skipif(HISTORY_SKIP is not None, reason=HISTORY_SKIP or "")


def internal_ids(files: dict[str, str]) -> list[str]:
    """Each ``file:line: id`` that matches the pattern, in file and line order."""
    return [
        f"{name}:{number}: {match.group()}"
        for name, text in sorted(files.items())
        for number, line in enumerate(text.splitlines(), start=1)
        for match in INTERNAL_ID.finditer(line)
    ]


def tracked_names() -> list[str]:
    done = subprocess.run(["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=True)
    return done.stdout.splitlines()


def scanned(files: dict[str, bytes]) -> dict[str, str]:
    """The texts that are scanned: every file that reads as text. No file is exempt."""
    texts = {}
    for name, data in files.items():
        try:
            texts[name] = data.decode()
        except UnicodeDecodeError:
            continue
    return texts


def tracked_files() -> dict[str, bytes]:
    return {name: (REPO_ROOT / name).read_bytes() for name in tracked_names() if (REPO_ROOT / name).is_file()}


@needs_checkout
def test_no_tracked_file_cites_an_internal_id():
    assert internal_ids(scanned(tracked_files())) == []


@needs_history
def test_no_commit_message_cites_an_internal_id():
    done = subprocess.run(
        ["git", "log", "--format=%H%n%B%x00"], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    messages = {}
    for entry in done.stdout.split("\0"):
        sha, _, body = entry.strip("\n").partition("\n")
        if sha:
            messages[sha[:12]] = body
    assert messages
    assert internal_ids(messages) == []


PLANTED = "# see " + "-".join(["Q", "R", "0042"]) + "\n"


def test_an_id_planted_in_any_tracked_path_is_found():
    planted = "-".join(["Q", "R", "0042"])
    paths = ["scripts/example.sh", "scripts/planted.sh"]
    files = {**{path: PLANTED.encode() for path in paths}, "README.md": b"plain\n"}
    assert internal_ids(scanned(files)) == [f"{path}:1: {planted}" for path in paths]


@pytest.mark.parametrize(
    "line",
    [
        "# see " + "-".join(["Q", "R", "0042"]),
        "fixed in " + "-".join(["Q", "0042"]) + ".",
        "(" + "-".join(["Q", "R", "0042"]) + ".3)",
        "Give the build log one form per case (" + "m" + "8)",
        "Compare with the judged median (" + "X" + "1, " + "F" + "20)",
        "a finding " + "-".join(["A", "M1"]) + " of the review",
        "the review's (" + "items 2" + " and 3)",
        "the logs these checks read (" + "review 3" + ", F4).",
        "# " + "Review 1" + " F6: a reader who subtracts",
    ],
)
def test_a_planted_id_is_found(line):
    assert internal_ids({"planted.txt": f"first\n{line}\n"}) == [f"planted.txt:2: {INTERNAL_ID.search(line).group()}"]


@pytest.mark.parametrize(
    "line",
    ["PRD R-11", "R-1 to R-14", "ISO-8601", "COCO-2017", "UTF-8", "sha256 ab-1234x", "Jetson Linux R39", "F1 (FP16)"],
)
def test_ordinary_text_is_not_an_id(line):
    assert internal_ids({"plain.txt": line}) == []


@needs_checkout
def test_no_tracked_text_file_holds_a_merge_conflict_marker():
    marker = re.compile(r"^(?:<{7}|={7}|>{7}|\|{7})", re.M)

    def markers(files: dict[str, str]) -> list[str]:
        return [
            f"{name}:{text.count(chr(10), 0, match.start()) + 1}"
            for name, text in sorted(files.items())
            for match in marker.finditer(text)
        ]

    # The planted markers are built from parts, so this file does not match itself.
    conflict = "plain\n" + "<" * 7 + " ours\nx\n" + "|" * 7 + " base\nb\n" + "=" * 7 + "\ny\n" + ">" * 7 + " theirs\n"
    planted = {"README.md": conflict.encode(), "docs/plain.md": b"plain\n", "scripts/tool.py": b"x = '=' * 7\n"}
    assert markers(scanned(planted)) == ["README.md:2", "README.md:4", "README.md:6", "README.md:8"]
    assert markers(scanned(tracked_files())) == []


# A sha256 written in a RECORD.txt names a file shipped in the tree, or its line carries the REDACTED marker: a hash
# of a raw file that is not shipped would let a reader confirm a guess at what was redacted.
RECORD_SHA256 = re.compile(r"(?<![0-9A-Fa-f])[0-9A-Fa-f]{64}(?![0-9A-Fa-f])")
REDACTED_MARKER = re.compile(r"\bREDACTED\b")


def record_sha_problems(files: dict[str, bytes]) -> list[str]:
    """Each ``file:line: sha`` in a RECORD.txt that is no shipped file's sha256 and whose line is not REDACTED."""
    shipped = {hashlib.sha256(data).hexdigest() for data in files.values()}
    return [
        f"{name}:{number}: {match.group()}"
        for name, text in sorted(scanned(files).items())
        if Path(name).name == "RECORD.txt"
        for number, line in enumerate(text.splitlines(), start=1)
        if not REDACTED_MARKER.search(line)
        for match in RECORD_SHA256.finditer(line)
        if match.group().lower() not in shipped
    ]


@needs_checkout
def test_every_sha256_in_a_record_names_a_shipped_file():
    assert record_sha_problems(tracked_files()) == []


def test_a_record_sha256_of_no_shipped_file_is_found():
    kept = b"a shipped log\n"
    raw = hashlib.sha256(b"a raw log that is not shipped\n").hexdigest()
    record = (
        f"KEPT logs/a.log sha256 {hashlib.sha256(kept).hexdigest()}\n"
        f"RAW logs/a.log sha256 {raw}\n"
        f"RAW logs/b.log sha256 {raw} REDACTED\n"
        f"RAW logs/c.log sha256 {raw.upper()}\n"
    )
    planted = {"runs-attempts/x/RECORD.txt": record.encode(), "runs-attempts/x/logs/a.log": kept}
    assert record_sha_problems(planted) == [
        f"runs-attempts/x/RECORD.txt:2: {raw}",
        f"runs-attempts/x/RECORD.txt:4: {raw.upper()}",
    ]


RAW = hashlib.sha256(b"a raw log that is not shipped\n").hexdigest()


@pytest.mark.parametrize(
    "line, found",
    [
        (RAW, RAW),
        (f"RAW logs/a.log sha256={RAW}", RAW),
        (f"RAW logs/a.log sha256:{RAW}.", RAW),
        (f"RAW logs/a.log ({RAW.upper()})", RAW.upper()),
        (f"RAW logs/a.log {RAW[:32].upper()}{RAW[32:]}", RAW[:32].upper() + RAW[32:]),
        (f"RAW logs/a.log redacted {RAW}", RAW),
    ],
)
def test_each_form_of_an_unshipped_record_sha256_is_found(line, found):
    planted = {"runs-attempts/x/RECORD.txt": f"first\n{line}\n".encode()}
    assert record_sha_problems(planted) == [f"runs-attempts/x/RECORD.txt:2: {found}"]


@pytest.mark.parametrize(
    "line",
    [
        f"RAW logs/a.log sha256 {RAW} REDACTED",
        f"REDACTED {RAW}",
        f"a longer hex string {RAW}0",
        f"KEPT logs/a.log sha256 {RAW}",
    ],
)
def test_a_redacted_or_shipped_record_sha256_passes(line):
    planted = {"runs-attempts/x/RECORD.txt": f"{line}\n".encode(), "runs-attempts/x/logs/a.log": b"kept\n"}
    if line.startswith("KEPT"):
        planted["runs-attempts/x/raw.log"] = b"a raw log that is not shipped\n"
    assert record_sha_problems(planted) == []


def test_a_sha256_outside_a_record_is_not_checked():
    assert record_sha_problems({"runs-attempts/x/NOTES.txt": f"{RAW}\n".encode()}) == []
