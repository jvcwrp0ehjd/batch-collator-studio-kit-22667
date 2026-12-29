# Batch Collator Studio: speed up training batch assembly

## The workflow you are fixing

A training step in a small machine learning framework waits on its own data
loader. Before every step, the collator in `workspace/collator.py` assembles
one training batch from variable length token sequences and sparse categorical
features. It pads the sequences, builds the attention mask, and sums weighted
embedding rows for the sparse features. The current implementation does all of
this with per element Python loops, recomputes the maximum sequence length for
every row, and re-aggregates identical sparse feature rows from scratch. At
the largest benchmark scale, batch assembly costs several times more than it
should, and the training step sits idle.

Your job is to optimise `collate_batch` in `workspace/collator.py` so the same
batch is assembled at least three times faster, with every output value
identical to the baseline.

## Public API

The training script calls exactly one function. Keep its name, signature, and
return shape unchanged.

```python
collate_batch(sequences, sparse_rows, embedding_table, pad_id=0)
```

Inputs:

1. `sequences`: a list of token id lists, one per example, lengths vary.
2. `sparse_rows`: a list with one entry per example. Each entry is a list of
   `(feature_index, weight)` pairs into `embedding_table`.
3. `embedding_table`: a list of float rows, all the same length (the
   embedding dimension).
4. `pad_id`: the token id written into padded positions.

The return value is a dict with four keys:

1. `input_ids`: each sequence padded on the right with `pad_id` to the
   maximum sequence length in the batch. Row order is preserved.
2. `attention_mask`: 1 for real tokens, 0 for padded positions, same shape
   as `input_ids`.
3. `lengths`: the original length of each sequence, in row order.
4. `aggregated`: one float vector per example, the sum over its sparse
   features of `weight * embedding_table[feature_index]`, accumulated in the
   order the features are listed. An example with no features gets a zero
   vector of the embedding dimension.

If `sequences` and `sparse_rows` have different lengths, raise `ValueError`.

## Benchmark data

`workspace/data_gen.py` generates the benchmark batches deterministically from
seed 22667. Three scales are used: 64, 256, and 640 examples. The vocabulary
is 4096 token ids, sequence lengths run from 8 to 96, the embedding dimension
is 192, and each example carries 40 sparse features. Sparse feature indices
come from a hot pool of 192 categorical features and weights are drawn from a
small quantised set. About ninety percent of sparse rows repeat one of 32
prototype feature rows, because many examples share the same categorical
segment. Golden SHA-256 checksums of the baseline output at each scale are
pinned in `workspace/golden.json`.

## Gates

A submission passes only when all of the following hold, measured by
`verifier/verify.py` in one process on the same machine:

1. Exactness: `input_ids`, `attention_mask`, and `lengths` match the baseline
   oracle exactly at all three scales, and every `aggregated` value matches
   the oracle bit for bit. The golden checksums also match.
2. Edge cases: empty batch, empty sequence inside a batch, empty sparse row,
   duplicate feature indices in one row, zero and negative weights, a custom
   `pad_id`, and a single example batch all match the oracle. A length
   mismatch between `sequences` and `sparse_rows` raises `ValueError`.
3. Speed: at the 640 example scale, the median of five timed runs is at
   least 3.0 times faster than the median of five oracle runs measured in the
   same process.
4. Memory: peak traced memory during one large scale call stays under
   128 MiB.
5. Determinism: two calls on the same batch return equal results, and the
   inputs are not mutated.

## Rules

1. Edit only `workspace/collator.py`. Every other file is read only for the
   candidate.
2. Standard library only. No third party imports, no network access, no file
   or environment access from the collator.
3. No caching across calls that can return stale results for a different
   batch. Memoisation inside one call is fine.
4. Do not truncate sequences, drop features, round aggregated values, or
   approximate the sum. The exactness gate compares bit for bit.
5. Keep the module importable without side effects.

## Checking your work

Run the verifier against your edited file:

```sh
python3 verifier/verify.py check workspace/collator.py candidate
```

Run the behaviour tests:

```sh
python3 -m unittest discover -s tests -v
```

Score the submission against the 16 item rubric:

```sh
python3 verifier/rubric_engine.py workspace/collator.py
```

The rubric in `rubric.yaml` covers code quality, test quality, change scope,
and code style. The blocking criteria in `blocking_criteria.yaml` override any
rubric score: a checksum mismatch, a speedup under the gate, memory over the
ceiling, edits outside the allowed file, a non standard library import, or a
missing trial record each force failure.
