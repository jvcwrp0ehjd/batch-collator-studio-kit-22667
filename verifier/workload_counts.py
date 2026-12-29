"""Count the repeated work in the seeded benchmark batches.

Prints, per scale, how many sparse rows are distinct, how many distinct
(feature, weight) pairs occur, and the multiply add counts for the baseline
versus an implementation that aggregates each distinct sparse row once.
These counts explain why a pure standard library optimisation reaches the
speedup gate without numpy or C extensions: the win is removed work, not
faster arithmetic.
"""

import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "workspace"))

import data_gen  # noqa: E402


def main():
    """Print workload counts for every benchmark scale as JSON."""
    _table, batches = data_gen.load_scales()
    report = {}
    for size in data_gen.SCALES:
        _sequences, sparse_rows = batches[size]
        distinct_rows = len({tuple(row) for row in sparse_rows})
        distinct_pairs = len({pair for row in sparse_rows for pair in row})
        per_row = data_gen.FEATURES_PER_EXAMPLE * data_gen.EMBEDDING_DIM
        report[str(size)] = {
            "examples": size,
            "distinct_sparse_rows": distinct_rows,
            "distinct_feature_weight_pairs": distinct_pairs,
            "total_feature_pairs": sum(len(row) for row in sparse_rows),
            "baseline_multiply_adds": size * per_row,
            "distinct_row_multiply_adds": distinct_rows * per_row,
            "aggregation_work_ratio": round(size / distinct_rows, 3),
        }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
