# Performance analysis: why the speedup is real in pure Python

A fair question about this task is how a standard library only optimisation,
with no numpy and no C extension, reaches a four to five times speedup. The
answer is that the win comes from removing repeated work that the baseline
performs, not from faster arithmetic. The counts below are produced by
`python3 verifier/workload_counts.py` on the seeded batches and committed at
`evidence/workload_counts.json`.

## The repeated work, counted

At the 640 example scale:

1. The baseline aggregates every sparse row from scratch: 640 rows times 40
   features times 192 embedding dimensions is 4,915,200 multiply add steps,
   each one a Python level loop iteration.
2. Only 101 of the 640 sparse rows are distinct, because about ninety
   percent repeat one of 32 prototype rows. Aggregating each distinct row
   once is 101 times 40 times 192, which is 775,680 multiply add steps. That
   is 6.337 times less aggregation work before any constant factor gains.
3. Only 1,424 distinct (feature, weight) pairs occur out of 25,600 total
   feature pairs, because feature indices come from a hot pool of 192 and
   weights take eight quantised values. Caching scaled embedding rows per
   pair removes most repeated scaling.
4. The baseline also recomputes the maximum sequence length by scanning all
   640 sequences for every row, appends padding and mask elements one at a
   time, and recounts each mask to derive lengths. Bulk slice assignment and
   concatenation remove that quadratic scan and the per element appends.
5. The remaining accumulation uses `map` with `operator.add` in the
   reference, which runs the per element addition in C while preserving the
   exact accumulation order, so outputs stay bit identical.

## Why the measured speedup is smaller than the work ratio

Aggregation is roughly three quarters of baseline time, and the optimised
code still builds the full padded output, masks, and aggregated vectors for
640 examples, plus memo keys and copies. A 6.337 times reduction in the
dominant phase plus bulk padding therefore lands at the measured 4.085 times
for the reference and 5.112 times for the alternate implementation, which
groups rows first and copies less. Both numbers are medians of five runs
against the oracle median in the same process, recorded in
`qa_artifacts/oracle_verified.log` and `qa_artifacts/alt_verified.log`, and
the padding only negative control shows that fixing padding alone reaches
only 1.044 times, which confirms aggregation dominates.

## Independent reproduction

The public repository was cloned fresh into a clean directory and
`sh qa_artifacts/verify_all.sh` was run there with only Python 3.12 standard
library available. It exited 0 in about 40 seconds with the baseline failing,
both solutions passing, all four negative controls rejected, rubric 16 of 16,
13 tests OK, and checksums OK. The captured output is committed at
`qa_artifacts/clean_clone_run.log`.
