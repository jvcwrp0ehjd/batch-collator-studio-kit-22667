"""Deterministic synthetic benchmark data for the batch collator task.

All batches are generated from seed 22667 with fixed parameters. The data is
synthetic: token ids, sparse feature indices, and quantised weights have no
relation to any real dataset. Running this module as a script regenerates
workspace/golden.json from the baseline collator output.
"""

import hashlib
import json
import pathlib
import random

SEED = 22667
VOCABULARY = 4096
EMBEDDING_DIM = 192
FEATURES_PER_EXAMPLE = 40
HOT_FEATURE_POOL = 192
PROTOTYPE_ROWS = 32
PROTOTYPE_SHARE = 0.9
MIN_SEQUENCE_LEN = 8
MAX_SEQUENCE_LEN = 96
SCALES = (64, 256, 640)
WEIGHTS = (-1.5, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 1.5)


def make_embedding_table(rng):
    """Build the synthetic embedding table for the full vocabulary."""
    return [
        [rng.uniform(-1.0, 1.0) for _ in range(EMBEDDING_DIM)]
        for _ in range(VOCABULARY)
    ]


def make_prototypes(rng):
    """Build the prototype sparse rows shared by most examples."""
    prototypes = []
    for _ in range(PROTOTYPE_ROWS):
        indices = rng.sample(range(HOT_FEATURE_POOL), FEATURES_PER_EXAMPLE)
        prototypes.append(tuple((index, rng.choice(WEIGHTS)) for index in indices))
    return prototypes


def make_batch(rng, prototypes, size):
    """Build one batch of sequences and sparse rows of the given size."""
    sequences = []
    sparse_rows = []
    for _ in range(size):
        length = rng.randint(MIN_SEQUENCE_LEN, MAX_SEQUENCE_LEN)
        sequences.append([rng.randrange(VOCABULARY) for _ in range(length)])
        if rng.random() < PROTOTYPE_SHARE:
            sparse_rows.append(list(rng.choice(prototypes)))
        else:
            indices = rng.sample(range(HOT_FEATURE_POOL), FEATURES_PER_EXAMPLE)
            sparse_rows.append([(index, rng.choice(WEIGHTS)) for index in indices])
    return sequences, sparse_rows


def load_scales():
    """Return the embedding table and one batch per scale, deterministically."""
    rng = random.Random(SEED)
    table = make_embedding_table(rng)
    prototypes = make_prototypes(rng)
    batches = {}
    for size in SCALES:
        batches[size] = make_batch(rng, prototypes, size)
    return table, batches


def output_checksum(result):
    """Return the SHA-256 checksum of a collator result in canonical form."""
    canonical = json.dumps(result, separators=(",", ":"), sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def main():
    """Regenerate golden.json from the baseline collator."""
    import collator

    table, batches = load_scales()
    golden = {}
    for size in SCALES:
        sequences, sparse_rows = batches[size]
        result = collator.collate_batch(sequences, sparse_rows, table)
        golden[str(size)] = output_checksum(result)
    target = pathlib.Path(__file__).with_name("golden.json")
    target.write_text(json.dumps(golden, indent=2, sort_keys=True) + "\n")
    print("wrote", target)
    for size in SCALES:
        print(size, golden[str(size)])


if __name__ == "__main__":
    main()
