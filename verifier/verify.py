"""Exactness, timing, and memory verifier for the batch collator task.

Usage:
    python3 verifier/verify.py check <impl_path> <label>
    python3 verifier/verify.py all
    python3 verifier/verify.py negatives
    python3 verifier/verify.py spdx

The oracle below is the slow baseline logic, embedded so a candidate file can
be graded in place. Timing uses the median of five runs at the 640 example
scale for both the candidate and the oracle in the same process. The oracle
median is measured once per process and reused across checks in that process.
"""

import ast
import copy
import importlib.util
import json
import pathlib
import statistics
import sys
import time
import tracemalloc

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "workspace"))

import data_gen  # noqa: E402

MIN_SPEEDUP = 3.0
MAX_PEAK_MIB = 128.0
TIMING_RUNS = 5
NEGATIVE_CONTROLS = (
    "truncation",
    "stale_cache",
    "rounded_aggregation",
    "padding_only",
)

_TABLE = None
_BATCHES = None
_GOLDEN = None
_ORACLE_MEDIAN_MS = {}


def oracle_collate(sequences, sparse_rows, embedding_table, pad_id=0):
    """Slow baseline oracle with the exact semantics candidates must match."""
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


def load_batches():
    """Load the seeded table, batches, and golden checksums once."""
    global _TABLE, _BATCHES, _GOLDEN
    if _TABLE is None:
        _TABLE, _BATCHES = data_gen.load_scales()
        golden_path = ROOT / "workspace" / "golden.json"
        _GOLDEN = json.loads(golden_path.read_text())
    return _TABLE, _BATCHES, _GOLDEN


def load_impl(path):
    """Import a collator implementation module from a file path."""
    path = pathlib.Path(path)
    if not path.is_absolute():
        path = ROOT / path
    spec = importlib.util.spec_from_file_location("candidate_collator", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def edge_cases():
    """Small hand built cases covering the documented edge behaviour."""
    table = [[1.0, 2.0, 3.0], [0.5, -1.0, 2.0], [4.0, 0.0, -0.5]]
    return [
        ([], [], table, 0),
        ([[7]], [[(0, 1.0)]], table, 0),
        ([[], [1, 2], [3]], [[], [(1, 0.5)], [(2, -1.0), (2, 2.0)]], table, 9),
        ([[5, 5, 5], [6]], [[(0, 0.0), (1, -0.25)], []], table, 0),
        ([[1], [2, 3, 4, 5]], [[(2, 1.5)], [(0, 1.0), (0, 1.0), (1, 0.5)]], table, 3),
    ]


def check_exactness(collate):
    """Compare a candidate against the oracle and golden checksums."""
    table, batches, golden = load_batches()
    details = []
    ok = True
    for size in data_gen.SCALES:
        sequences, sparse_rows = batches[size]
        expected = oracle_collate(sequences, sparse_rows, table)
        actual = collate(sequences, sparse_rows, table)
        match = actual == expected
        checksum = data_gen.output_checksum(actual)
        golden_match = checksum == golden[str(size)]
        details.append(
            "scale %d exact=%s golden=%s checksum=%s"
            % (size, match, golden_match, checksum[:16])
        )
        ok = ok and match and golden_match
    sequences, sparse_rows = batches[256]
    fresh_sequences = copy.deepcopy(sequences)
    fresh_sparse = copy.deepcopy(sparse_rows)
    fresh_sequences[0][0] = (fresh_sequences[0][0] + 1) % data_gen.VOCABULARY
    index, weight = fresh_sparse[0][0]
    fresh_sparse[0][0] = (index, weight + 0.25)
    fresh_match = collate(fresh_sequences, fresh_sparse, table) == oracle_collate(
        fresh_sequences, fresh_sparse, table
    )
    details.append("fresh batch same size exact=%s" % fresh_match)
    ok = ok and fresh_match
    return ok, details


def check_edges(collate):
    """Compare a candidate against the oracle on the edge cases."""
    ok = True
    for sequences, sparse_rows, table, pad_id in edge_cases():
        actual = collate(
            copy.deepcopy(sequences), copy.deepcopy(sparse_rows), table, pad_id
        )
        expected = oracle_collate(sequences, sparse_rows, table, pad_id)
        ok = ok and actual == expected
    try:
        collate([[1]], [], [[1.0]])
        mismatch_raises = False
    except ValueError:
        mismatch_raises = True
    return ok and mismatch_raises, mismatch_raises


def median_ms(function, sequences, sparse_rows, table, runs):
    """Median wall time in milliseconds over the given number of runs."""
    samples = []
    for _ in range(runs):
        start = time.perf_counter()
        function(sequences, sparse_rows, table)
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples), samples


def oracle_median_ms(runs):
    """Oracle median at the large scale, measured once per process."""
    if runs not in _ORACLE_MEDIAN_MS:
        table, batches, _golden = load_batches()
        sequences, sparse_rows = batches[640]
        median, samples = median_ms(oracle_collate, sequences, sparse_rows, table, runs)
        _ORACLE_MEDIAN_MS[runs] = (median, samples)
    return _ORACLE_MEDIAN_MS[runs]


def check_impl(path, label, runs=TIMING_RUNS):
    """Run every gate against one implementation and report the outcome."""
    module = load_impl(path)
    collate = module.collate_batch
    table, batches, _golden = load_batches()
    sequences, sparse_rows = batches[640]

    exact_ok, exact_details = check_exactness(collate)
    edge_ok, mismatch_raises = check_edges(collate)

    snapshot_sequences = copy.deepcopy(batches[64][0])
    snapshot_sparse = copy.deepcopy(batches[64][1])
    first = collate(batches[64][0], batches[64][1], table)
    second = collate(batches[64][0], batches[64][1], table)
    deterministic = first == second
    inputs_untouched = (
        batches[64][0] == snapshot_sequences and batches[64][1] == snapshot_sparse
    )

    impl_median, impl_samples = median_ms(collate, sequences, sparse_rows, table, runs)
    oracle_median, oracle_samples = oracle_median_ms(runs)
    speedup = oracle_median / impl_median if impl_median > 0 else 0.0

    tracemalloc.start()
    collate(sequences, sparse_rows, table)
    _current, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mib = peak / (1024.0 * 1024.0)

    passed = (
        exact_ok
        and edge_ok
        and deterministic
        and inputs_untouched
        and speedup >= MIN_SPEEDUP
        and peak_mib <= MAX_PEAK_MIB
    )
    result = {
        "label": label,
        "path": str(path),
        "passed": passed,
        "exact": exact_ok,
        "edge_cases": edge_ok,
        "length_mismatch_raises": mismatch_raises,
        "deterministic": deterministic,
        "inputs_untouched": inputs_untouched,
        "impl_median_ms": round(impl_median, 3),
        "oracle_median_ms": round(oracle_median, 3),
        "impl_samples_ms": [round(sample, 3) for sample in impl_samples],
        "oracle_samples_ms": [round(sample, 3) for sample in oracle_samples],
        "speedup": round(speedup, 3),
        "peak_memory_mib": round(peak_mib, 3),
        "exactness_details": exact_details,
    }
    return result


def print_result(result):
    """Print one check result in a stable human readable form."""
    print("label=%s path=%s" % (result["label"], result["path"]))
    for detail in result["exactness_details"]:
        print("  " + detail)
    print(
        "  exact=%s edge_cases=%s mismatch_raises=%s deterministic=%s "
        "inputs_untouched=%s"
        % (
            result["exact"],
            result["edge_cases"],
            result["length_mismatch_raises"],
            result["deterministic"],
            result["inputs_untouched"],
        )
    )
    print(
        "  impl_median_ms=%.3f oracle_median_ms=%.3f speedup=%.3f "
        "peak_memory_mib=%.3f"
        % (
            result["impl_median_ms"],
            result["oracle_median_ms"],
            result["speedup"],
            result["peak_memory_mib"],
        )
    )
    print("  impl_samples_ms=%s" % result["impl_samples_ms"])
    print("  oracle_samples_ms=%s" % result["oracle_samples_ms"])
    print("RESULT %s %s" % (result["label"], "PASS" if result["passed"] else "FAIL"))


def spdx_inventory():
    """Scan imports and build the SPDX inventory for this package."""
    stdlib = sys.stdlib_module_names
    found = set()
    offenders = []
    for folder in ("workspace", "solution", "verifier", "tests"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            tree = ast.parse(path.read_text())
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name.split(".")[0] for alias in node.names]
                elif isinstance(node, ast.ImportFrom):
                    if node.level:
                        continue
                    names = [(node.module or "").split(".")[0]]
                else:
                    continue
                for name in names:
                    if not name:
                        continue
                    found.add(name)
                    if name not in stdlib and name not in (
                        "collator",
                        "data_gen",
                        "verify",
                    ):
                        offenders.append("%s imports %s" % (path.name, name))
    inventory = {
        "components": [
            {
                "name": "python-standard-library",
                "version": "3.12.7",
                "spdx": "PSF-2.0",
                "source": "python:3.12.7-slim-bookworm",
            },
            {
                "name": "batch-collator-studio-kit",
                "version": "1.0.0",
                "spdx": "MIT",
                "source": "original code and synthetic data written for this task",
            },
        ],
        "third_party_dependencies": [],
        "copyleft_dependencies": 0,
        "imports_found": sorted(found),
        "non_stdlib_imports": offenders,
        "ai_training_grant": True,
    }
    return inventory


def run_negatives(runs=TIMING_RUNS):
    """Check every negative control and confirm each one is rejected."""
    results = []
    for name in NEGATIVE_CONTROLS:
        path = "verifier/negative_controls/%s.py" % name
        result = check_impl(path, name, runs=runs)
        result["rejected"] = not result["passed"]
        results.append(result)
    return results


def main(argv):
    """Dispatch the verifier subcommands."""
    if len(argv) >= 2 and argv[1] == "check":
        result = check_impl(argv[2], argv[3])
        print_result(result)
        return 0 if result["passed"] else 1
    if len(argv) >= 2 and argv[1] == "negatives":
        results = run_negatives()
        for result in results:
            print_result(result)
        print(json.dumps(results, indent=2, sort_keys=True))
        return 0 if all(result["rejected"] for result in results) else 1
    if len(argv) >= 2 and argv[1] == "spdx":
        inventory = spdx_inventory()
        print(json.dumps(inventory, indent=2, sort_keys=True))
        return 0 if not inventory["non_stdlib_imports"] else 1
    if len(argv) >= 2 and argv[1] == "all":
        expectations = []
        nop = check_impl("verifier/negative_controls/nop_baseline.py", "nop")
        print_result(nop)
        expectations.append(("nop fails", not nop["passed"]))
        reference = check_impl("solution/reference/collator.py", "reference")
        print_result(reference)
        expectations.append(("reference passes", reference["passed"]))
        alternate = check_impl("solution/alt_impl/collator.py", "alt_impl")
        print_result(alternate)
        expectations.append(("alt_impl passes", alternate["passed"]))
        for result in run_negatives():
            print_result(result)
            expectations.append(
                ("negative %s rejected" % result["label"], result["rejected"])
            )
        inventory = spdx_inventory()
        expectations.append(
            ("spdx scan clean", not inventory["non_stdlib_imports"])
        )
        print(
            "spdx imports=%s copyleft_dependencies=%d"
            % (inventory["imports_found"], inventory["copyleft_dependencies"])
        )
        trial_path = ROOT / "trial" / "trial_score.json"
        trial_ok = False
        if trial_path.exists():
            try:
                trial_ok = bool(json.loads(trial_path.read_text()))
            except json.JSONDecodeError:
                trial_ok = False
        expectations.append(("trial record present", trial_ok))
        print("trial_record_present=%s" % trial_ok)
        for name, ok in expectations:
            print("EXPECT %s %s" % (name, "OK" if ok else "BROKEN"))
        all_ok = all(ok for _name, ok in expectations)
        print("VERIFY_ALL %s" % ("PASS" if all_ok else "FAIL"))
        return 0 if all_ok else 1
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
