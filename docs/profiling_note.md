# Profiling note: where batch assembly time goes

This note records what a candidate can observe before optimising. It maps the
cost across the three phases of `collate_batch` at the 640 example scale and
deliberately does not name the winning technique.

## Method

The baseline in `workspace/collator.py` was timed phase by phase on the seeded
large batch from `workspace/data_gen.py`, median of five runs in one process,
on a 2 vCPU container class machine. Phase boundaries were measured by
running instrumented copies of the baseline with each phase isolated.

## Observations

1. Sparse aggregation dominates. Each example sums 40 weighted embedding rows
   of dimension 192, so one batch performs about 4.9 million multiply add
   steps in nested Python loops. This phase is roughly three quarters of the
   total time.
2. Padding and mask construction is the second cost. The baseline appends one
   element at a time for both `input_ids` and `attention_mask`, then recounts
   the mask to derive each length.
3. The maximum sequence length is recomputed by scanning every sequence for
   every row, which is quadratic in the batch size and pure waste.
4. The data has structure the baseline ignores. About ninety percent of
   sparse rows repeat one of 32 prototype feature rows, feature indices come
   from a hot pool of 192, and weights take only eight quantised values. The
   baseline re-aggregates identical rows and re-scales identical embedding
   rows on every occurrence.
5. Memory is not the constraint at this scale. The output structures are a
   few tens of megabytes, well under the 128 MiB ceiling, so a solution may
   spend some memory inside one call to save time. Caching across calls is
   not allowed to return stale results.

## What good looks like

A passing solution keeps every output bit identical, including the order in
which feature contributions are accumulated, while removing the repeated
work above. The verifier measures the median of five runs against the oracle
median in the same process, so small constant factor tricks on the padding
phase alone do not reach the threefold gate; the aggregation phase has to get
faster too. The negative control `verifier/negative_controls/padding_only.py`
demonstrates exactly that failure mode.
