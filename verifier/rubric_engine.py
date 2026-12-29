"""Executable 16 item rubric engine for the batch collator task.

Usage:
    python3 verifier/rubric_engine.py <impl_path>
    python3 verifier/rubric_engine.py <impl_path> write

The second form also writes evidence/rubric_result.json. Items are grouped as
code quality, test quality, change scope, and code style, four per group,
matching rubric.yaml. Blocking criteria from blocking_criteria.yaml are
evaluated alongside and override the score.
"""

import ast
import inspect
import json
import os
import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "verifier"))

import verify  # noqa: E402

BANNED_ACCESS = ("socket", "urllib", "requests", "open(", "os.environ", "subprocess")


def read_text(relative):
    """Read a repository file as text, empty string when missing."""
    path = ROOT / relative
    return path.read_text() if path.exists() else ""


def score_impl(impl_path):
    """Score one implementation against the 16 rubric items."""
    result = verify.check_impl(impl_path, "rubric-candidate")
    source = pathlib.Path(impl_path)
    if not source.is_absolute():
        source = ROOT / source
    text = source.read_text()
    tree = ast.parse(text)
    module = verify.load_impl(impl_path)

    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imports.add(node.module.split(".")[0])
    stdlib_only = imports.issubset(sys.stdlib_module_names)
    no_banned_access = not any(token in text for token in BANNED_ACCESS)

    signature = list(inspect.signature(module.collate_batch).parameters)
    api_preserved = signature == [
        "sequences",
        "sparse_rows",
        "embedding_table",
        "pad_id",
    ]

    patch_text = read_text("solution/reference.patch")
    patch_files = [
        line[len("+++ b/"):].strip()
        for line in patch_text.splitlines()
        if line.startswith("+++ b/")
    ]
    scope_ok = patch_files == ["workspace/collator.py"]

    test_env = dict(os.environ)
    test_env["COLLATOR_IMPL"] = str(source)
    test_run = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
        cwd=ROOT,
        env=test_env,
        capture_output=True,
        text=True,
    )
    tests_pass = test_run.returncode == 0

    test_text = read_text("tests/test_collator.py")
    test_count = test_text.count("def test_")
    behaviour_only = "inspect" not in test_text and "_memo" not in test_text

    negatives = verify.run_negatives(runs=3)
    negatives_rejected = all(item["rejected"] for item in negatives)

    golden_text = read_text("workspace/golden.json")
    try:
        golden = json.loads(golden_text)
        golden_ok = sorted(golden) == ["256", "64", "640"] and result["exact"]
    except json.JSONDecodeError:
        golden_ok = False

    function_node = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "collate_batch"
    )
    docstrings_ok = bool(ast.get_docstring(tree)) and bool(
        ast.get_docstring(function_node)
    )
    lines_ok = all(len(line) <= 100 for line in text.splitlines())
    markers_ok = not any(marker in text for marker in ("TODO", "FIXME", "XXX"))

    items = [
        ("CQ1", "code_quality", result["exact"]),
        ("CQ2", "code_quality", result["edge_cases"]),
        (
            "CQ3",
            "code_quality",
            result["speedup"] >= verify.MIN_SPEEDUP,
        ),
        (
            "CQ4",
            "code_quality",
            result["peak_memory_mib"] <= verify.MAX_PEAK_MIB
            and result["inputs_untouched"],
        ),
        ("TQ1", "test_quality", tests_pass),
        ("TQ2", "test_quality", test_count >= 8 and behaviour_only),
        ("TQ3", "test_quality", negatives_rejected),
        ("TQ4", "test_quality", golden_ok),
        ("CS1", "change_scope", scope_ok),
        ("CS2", "change_scope", stdlib_only),
        ("CS3", "change_scope", no_banned_access),
        ("CS4", "change_scope", api_preserved),
        ("ST1", "code_style", docstrings_ok),
        ("ST2", "code_style", lines_ok),
        ("ST3", "code_style", markers_ok),
        ("ST4", "code_style", result["deterministic"]),
    ]
    rubric_ids = [
        line.split("id:")[1].strip()
        for line in read_text("rubric.yaml").splitlines()
        if "id:" in line
    ]
    ids_match = rubric_ids == [item[0] for item in items]

    trial_path = ROOT / "trial" / "trial_score.json"
    trial_present = trial_path.exists()
    blocking = [
        ("BC1", not result["exact"]),
        ("BC2", result["speedup"] < verify.MIN_SPEEDUP),
        ("BC3", result["peak_memory_mib"] > verify.MAX_PEAK_MIB),
        ("BC4", not scope_ok),
        ("BC5", not stdlib_only or not no_banned_access),
        ("BC6", not trial_present),
        ("BC7", not result["exact"]),
    ]
    score = sum(1 for _id, _group, ok in items if ok)
    passed = score == 16 and ids_match and not any(flag for _id, flag in blocking)
    return {
        "impl": str(impl_path),
        "score": score,
        "total": 16,
        "passed": passed,
        "rubric_ids_match_yaml": ids_match,
        "items": [
            {"id": item_id, "group": group, "passed": ok}
            for item_id, group, ok in items
        ],
        "blocking_triggered": [item_id for item_id, flag in blocking if flag],
        "speedup": result["speedup"],
        "impl_median_ms": result["impl_median_ms"],
        "oracle_median_ms": result["oracle_median_ms"],
        "peak_memory_mib": result["peak_memory_mib"],
        "test_count": test_count,
        "negatives_rejected": [item["label"] for item in negatives if item["rejected"]],
    }


def main(argv):
    """Score the given implementation and print the rubric result."""
    if len(argv) < 2:
        print(__doc__)
        return 2
    outcome = score_impl(argv[1])
    for item in outcome["items"]:
        print(
            "%s %s %s"
            % (item["id"], item["group"], "PASS" if item["passed"] else "FAIL")
        )
    print(
        "speedup=%.3f impl_median_ms=%.3f oracle_median_ms=%.3f "
        "peak_memory_mib=%.3f"
        % (
            outcome["speedup"],
            outcome["impl_median_ms"],
            outcome["oracle_median_ms"],
            outcome["peak_memory_mib"],
        )
    )
    print("blocking_triggered=%s" % outcome["blocking_triggered"])
    print("RUBRIC %d/%d %s" % (outcome["score"], outcome["total"],
                               "PASS" if outcome["passed"] else "FAIL"))
    if len(argv) >= 3 and argv[2] == "write":
        target = ROOT / "evidence" / "rubric_result.json"
        target.write_text(json.dumps(outcome, indent=2, sort_keys=True) + "\n")
        print("wrote %s" % target.relative_to(ROOT))
    return 0 if outcome["passed"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
