"""Training batch collator for a small machine learning framework.

Alternate implementation, deliberately different from the reference. Rows are
visited in length order and scattered back to their original positions,
padding is built by list concatenation, and sparse rows are grouped by their
exact feature tuple so each distinct row is aggregated once with a list
comprehension accumulator. Output values match the baseline bit for bit.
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

    total = len(sequences)
    input_ids = [None] * total
    attention_mask = [None] * total
    lengths = [0] * total
    by_length = sorted(range(total), key=lambda index: len(sequences[index]))
    for index in by_length:
        sequence = sequences[index]
        size = len(sequence)
        lengths[index] = size
        input_ids[index] = list(sequence) + [pad_id] * (max_len - size)
        attention_mask[index] = [1] * size + [0] * (max_len - size)

    groups = {}
    for index, features in enumerate(sparse_rows):
        groups.setdefault(tuple(features), []).append(index)

    aggregated = [None] * total
    for features, indices in groups.items():
        accumulator = [0.0] * dim
        for feature_index, weight in features:
            embedding = embedding_table[feature_index]
            accumulator = [
                current + weight * value
                for current, value in zip(accumulator, embedding)
            ]
        for index in indices:
            aggregated[index] = list(accumulator)

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "lengths": lengths,
        "aggregated": aggregated,
    }
