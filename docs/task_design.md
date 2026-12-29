# Task design: difficulty, calibration, and anti-cheat

## Why this is an expert task

The collator looks like a simple padding exercise until the candidate profiles
it. Padding fixes alone reach only about 1.04 times speedup, as the
`padding_only` negative control demonstrates, so the candidate must find that
sparse aggregation dominates, notice the repeated prototype rows and quantised
weights in the data, and remove that repeated work while preserving bit exact
float accumulation order. The exactness requirement rules out the obvious
approximations: truncation, rounding, dropping small weights, and reordering
the sum. The fresh batch check rules out cross call caching. A candidate who
only reaches for bulk padding fails; a candidate who caches across calls
fails; a candidate who approximates fails. The passing region is a real
algorithmic insight about the workload structure.

## Calibration

1. The 3.0 speedup gate sits well below both shipped solutions (reference
   4.085, alternate 5.112, trial 5.373, medians of five at the 640 scale), so
   ordinary machine variance does not flip a correct solution to failure,
   while the padding only shortcut at 1.044 and the baseline at 1.004 fail
   with a wide margin.
2. Timing compares candidate and oracle medians in the same process, so the
   gate is a ratio, not an absolute millisecond budget tied to one machine.
3. The 128 MiB memory ceiling is about ten times the reference peak of
   11.108 MiB, allowing generous memoisation inside one call while still
   blocking cache everything strategies at larger scales.
4. Three scales (64, 256, 640) check exactness where the deduplication ratio
   differs (1.882, 3.879, 6.337), so a solution tuned only for the large
   batch still has to be correct everywhere, and golden checksums pin the
   expected output independent of the oracle code.

## Anti-cheat coverage

1. Truncation control: fast, fails exactness at every scale.
2. Rounded aggregation control: fast, fails bit exactness.
3. Stale cache control: returns a previous result for a same size batch,
   caught by the fresh mutated batch check and the edge cases.
4. Padding only control: exact, fails the speedup gate.
5. Change scope: the rubric checks the reference patch touches only
   `workspace/collator.py`, imports are standard library only, and the
   candidate contains no network, file, or environment access.
6. Blocking criteria override the rubric score for checksum mismatch, low
   speedup, memory excess, out of scope edits, banned imports or access, a
   missing trial record, and any truncation, dropping, or rounding.

## Grading determinism

Data generation is seeded, golden checksums are pinned, edge cases are hand
built, and the only nondeterministic element is wall clock timing, handled by
median of five and a ratio gate with wide margins on both sides. The full
verification runs offline in about 40 seconds on 2 vCPU with Python 3.12
standard library only, inside the 300 second verifier timeout in task.yaml.
