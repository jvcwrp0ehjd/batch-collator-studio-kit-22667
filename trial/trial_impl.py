"""Isolated trial attempt at the batch collator optimisation.

Written from the instruction and profiling note only, without reading the
reference or alternate implementations. Bulk padding, concatenated masks, and
a per call memo of aggregated sparse rows keyed by the exact feature tuple.
"""


def collate_batch(sequences, sparse_rows, embedding_table, pad_id=0):
    """Assemble a padded training batch with sparse embedding aggregation."""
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
        input_ids.append(list(sequence) + [pad_id] * (max_len - size))
        attention_mask.append([1] * size + [0] * (max_len - size))
    memo = {}
    aggregated = []
    for features in sparse_rows:
        key = tuple(features)
        if key in memo:
            aggregated.append(list(memo[key]))
            continue
        accumulator = [0.0] * dim
        for feature_index, weight in features:
            embedding = embedding_table[feature_index]
            accumulator = [
                current + weight * value
                for current, value in zip(accumulator, embedding)
            ]
        memo[key] = tuple(accumulator)
        aggregated.append(accumulator)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "lengths": lengths,
        "aggregated": aggregated,
    }
