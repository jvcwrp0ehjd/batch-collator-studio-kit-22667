"""Training batch collator for a small machine learning framework.

Negative control: truncates every sequence to 32 tokens. Fast, but the
padded output differs from the baseline, so exactness must reject it.
Padding rows are written with bulk slice assignment,
masks are built by concatenation, scaled embedding rows are cached per
(feature, weight) pair inside the call, and identical sparse rows are
aggregated once and copied. Accumulation order per row is unchanged, so every
output value is bit identical to the baseline.
"""

from operator import add


def collate_batch(sequences, sparse_rows, embedding_table, pad_id=0):
    """Assemble a padded training batch with sparse embedding aggregation.

    sequences holds one token id list per example. sparse_rows holds one list
    of (feature_index, weight) pairs per example. embedding_table holds one
    float row per feature. Returns a dict with input_ids, attention_mask,
    lengths, and aggregated, all in the original row order.
    """
    if len(sequences) != len(sparse_rows):
        raise ValueError("sequences and sparse_rows must have equal length")
    dim = len(embedding_table[0]) if embedding_table else 0
    sequences = [sequence[:32] for sequence in sequences]
    max_len = max((len(sequence) for sequence in sequences), default=0)

    input_ids = []
    attention_mask = []
    lengths = []
    for sequence in sequences:
        size = len(sequence)
        lengths.append(size)
        row = [pad_id] * max_len
        row[:size] = sequence
        input_ids.append(row)
        attention_mask.append([1] * size + [0] * (max_len - size))

    scaled_rows = {}
    aggregated_memo = {}
    aggregated = []
    for features in sparse_rows:
        key = tuple(features)
        memoised = aggregated_memo.get(key)
        if memoised is not None:
            aggregated.append(list(memoised))
            continue
        accumulator = [0.0] * dim
        for feature_index, weight in features:
            scaled_key = (feature_index, weight)
            scaled = scaled_rows.get(scaled_key)
            if scaled is None:
                scaled = tuple(map(weight.__mul__, embedding_table[feature_index]))
                scaled_rows[scaled_key] = scaled
            accumulator = list(map(add, accumulator, scaled))
        aggregated_memo[key] = tuple(accumulator)
        aggregated.append(accumulator)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "lengths": lengths,
        "aggregated": aggregated,
    }
