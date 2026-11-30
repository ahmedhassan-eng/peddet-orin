# The judged window's rule

This file has two parts. The Rule is the text that was fixed on 2026-11-20, before the first window under it, and
that was the same at that window's commit; one line of it, in "What fails a run", was reworded on 2026-11-26 and is
otherwise as fixed. That line's original wording is not published, because it held a private name; the reword kept
its meaning. The commits that fixed the Rule, on 2026-11-20, and that added the two clauses the Outcome quotes, on
2026-11-24, are commits of the unpublished release branch, so the public history does not hold them. The Outcome,
after it, says what happened under the rule and where it was not followed, with dates. No window under the rule gave
a judged set.

## Rule

This rule decides which runs of the next measurement window are judged. It is fixed in the commit that holds this
file, before the window's first run, and it does not change during the window. The window runs at that commit only;
no file changes between its first run and its last.

### A run

A run is one pass of these 17 jobs, in this order, one at a time:

1. `python -m peddet_orin.gpu_check`
2. `python -m peddet_orin.export`
3. the FP16, INT8 and TensorRT FP32 engine builds, in that order
4. the FP32, FP16, INT8 and TensorRT FP32 evals, in that order
5. the FP32, FP16, INT8 and TensorRT FP32 benchmarks, in that order, each after its own QUIET gate
6. the deploy-style FP32, FP16, INT8 and TensorRT FP32 benchmarks, in that order, each after its own QUIET gate

A QUIET gate also runs at the start of each run, before the first job.

### The QUIET gate

Each gate is read after a 120 s settle and passes only if all of these hold at that reading:

- available memory is at least 6.0e9 bytes (5859375 kB);
- the one-minute load is below 1.0;
- no swap is in use, and no page was swapped out during the settle;
- no other workload runs: no watched unit is active except those the units file allows, and no allowed scope used
  more CPU over the settle than its budget.

The gates are read before each job, not during it. The one-minute load at the start of timing is recorded in every
benchmark log and reported beside its figures; it does not fail a run.

A gate that fails is tried again, up to 10 tries in all. The 120 s settle and the 10 tries are set by the run
script, which is outside this repository, and equal the defaults of `scripts/host/quiet.py gate` (`--settle 120`,
`--tries 10`); the QUIET lines record each try's number and the memory and load bounds, not the settle. These
bounds do not change after the window's first run.

### What fails a run

A run fails, and stops, at the first of these:

- a gate that fails all 10 tries;
- a job that exits non-zero, the GPU lock or the board's lock gate refused included;
- a log that reads `UNREADABLE` for the power mode or for a package version the logs record; the other-GPU-process
  count, which reads `UNREADABLE` on this board today (`QUEUE.md`), is not a failing field;
- a dirty tree, or a run that does not end with exactly 17 new logs.

A run that ends without any of these is complete.

### Attempts

- Every start of a run counts as one attempt, whether it stops before its first job, stops later, or completes.
- The window allows at most 6 attempts.
- The judged runs are the first three complete runs, in the order they ran.
- If fewer than three runs are complete after 6 attempts, the window gives no judged set, the published numbers
  stay as they are, and the attempts' logs are still committed.
- No run is chosen or dropped after its figures are seen.
- The logs of every attempt, complete or stopped, are committed under `runs-attempts/` with the run script's lines
  to where the attempt ended; the judged runs' logs are committed under `runs-repeat/`.

### The median

Each published cell is the median, over the three judged runs, of that run's own figure for the cell, as
`scripts/generate_table.py` takes it. Each cell's median is taken on its own. R-11's tolerances, as `PRD.md` states
them, judge each run against that median; a run that falls outside them is reported as OUT, not dropped.

## Outcome

- 2026-11-22: the first window under the rule ran at a commit of the unpublished release branch. It used all 6
  attempts and gave no complete run: every attempt stopped at the GPU job wrapper's lock check, before its first GPU
  job, so it gave no judged set. Its record is in `runs-attempts/window2/`; the directory names count the
  repository's measurement windows, not the windows under this rule.
- The rule provides for one window of at most 6 attempts. A second window, planned for 2026-11-25, was outside the
  rule, and it did not run.
- 2026-11-24: two clauses were added to the rule. The Rule section above does not hold them, since it is the text
  as fixed on 2026-11-20. As written then, they read:

  > - A trial of the window's start sequence may run at this commit before the window. It stops after the first GPU job's
  >   check, gives no figure that this rule judges, and is not a run or an attempt of the window. Its log is committed
  >   under `runs-attempts/` like any attempt's.
  > - If the second window also gives no judged set, the published numbers stay those of 0.1.1, release 0.1.2 is made
  >   anyway and states both windows, and no third window runs before its tag.

  The trial of
  2026-11-25 ran at a commit of the unpublished release branch and went past that check. The GPU check passed; the
  host wrapper, in trial mode, deferred the export job, and the run script counted the deferred job as a failure, so
  its record reads `ATTEMPT 1 end` with `result=fail job-export new-logs=0`. The run script then began a second
  attempt, which was stopped by TERM: the record ends `WINDOW STOPPED interrupted by TERM attempts=2`. The attempt
  lines are the run script's own count. The trial measured and exported nothing; its log is in
  `runs-attempts/trial-20261125/`.
- No later window ran before release 0.1.2. The published numbers stay those of 0.1.1, and release 0.1.2 says so.
- The Rule section above, from its heading to the line before this section's heading, has the sha256
  `3ee6581b35a331024523e45fe0876b9aff48d06e6567c024850045f8efd2c647`.
