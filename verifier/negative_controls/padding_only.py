"""Training batch collator for a small machine learning framework.

Assembles one training batch from variable length token sequences and sparse
categorical features: right padding, attention masks, lengths, and weighted
sparse embedding aggregation. This is the slow baseline the candidate must
optimise without changing any output value.

Negative control: padding and masks are built in bulk, but sparse
aggregation still uses the per element loop. Exact, but too slow, so the
speedup gate must reject it.
"""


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

    aggregated = []
    for features in sparse_rows:
        accumulator = [0.0] * dim
        for feature_index, weight in features:
            embedding = embedding_table[feature_index]
            for axis in range(dim):
                accumulator[axis] = accumulator[axis] + weight * embedding[axis]
        aggregated.append(accumulator)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "lengths": lengths,
        "aggregated": aggregated,
    }
