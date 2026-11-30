# SPDX-License-Identifier: Apache-2.0
"""The judged runs' benchmark logs, read straight from runs-repeat/ for the README stage-table tests."""

import json

import generate_table


def judged_stage_logs(kind: str, precision: str) -> list[dict]:
    """Each judged run's log of one benchmark kind and precision, read straight from the run directories."""
    logs = []
    for run in generate_table.repeat_dirs():
        (path,) = run.glob(f"{kind}_{precision}_2*.json")
        logs.append(json.loads(path.read_text())["results"])
    return logs
