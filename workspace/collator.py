"""Training batch collator for a small machine learning framework.

Assembles one training batch from variable length token sequences and sparse
categorical features: right padding, attention masks, lengths, and weighted
sparse embedding aggregation. This is the slow baseline the candidate must
optimise without changing any output value.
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

    input_ids = []
    attention_mask = []
    lengths = []
    for sequence in sequences:
        max_len = 0
        for other in sequences:
            if len(other) > max_len:
                max_len = len(other)
        row = []
        mask = []
        for position in range(max_len):
            if position < len(sequence):
                row.append(sequence[position])
                mask.append(1)
            else:
                row.append(pad_id)
                mask.append(0)
        count = 0
        for value in mask:
            count += value
        input_ids.append(row)
        attention_mask.append(mask)
        lengths.append(count)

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
