# Batch Collator Studio Kit

A Harbor format expert performance optimisation task for a synthetic machine
learning framework. A training step waits on its data loader: the collator in
`workspace/collator.py` pads variable length sequences, builds attention
masks, and sums sparse embedding rows with per element Python loops. The
candidate optimises that path for at least a threefold speedup with bit exact
outputs, under a 128 MiB memory ceiling, editing only
`workspace/collator.py`.

## Layout

1. `instruction.md` and `task.yaml`: the task brief and machine readable spec.
2. `workspace/`: the slow baseline collator, the seeded data generator, and
   golden checksums for the three benchmark scales.
3. `solution/`: the reference optimisation (`solve.sh`, `reference.patch`,
   `reference/collator.py`) and a distinct second implementation
   (`alt_impl.patch`, `alt_impl/collator.py`).
4. `verifier/`: the exactness and timing verifier, the 16 item rubric engine,
   and four negative controls that must all be rejected.
5. `rubric.yaml` and `blocking_criteria.yaml`: the executable scoring rules.
6. `trial/`: one isolated strong model trial with its output and score.
7. `evidence/`: acceptance matrix, rubric result, negative control results,
   and the SPDX inventory, all produced by real runs.
8. `qa_artifacts/`: the one command verification script, run logs, and the
   SHA-256 checksum manifest.
9. `docs/`: licence provenance and the profiling note.

## Reproduce the results (primary path, no Docker needed)

The only requirement is Python 3.12 with its standard library. Nothing is
installed, no network is used, and no container runtime is required.

```sh
git clone https://github.com/jvcwrp0ehjd/batch-collator-studio-kit-22667
cd batch-collator-studio-kit-22667
sh qa_artifacts/verify_all.sh
echo $?
```

Expected outcome, in about 40 seconds on a 2 vCPU machine: exit code 0 and
these lines in the output, with timings varying by machine but every speedup
for the reference and alternate implementations above the 3.0 gate.

```text
RESULT nop FAIL
RESULT reference PASS
RESULT alt_impl PASS
RESULT truncation FAIL
RESULT stale_cache FAIL
RESULT rounded_aggregation FAIL
RESULT padding_only FAIL
VERIFY_ALL PASS
RUBRIC 16/16 PASS
Ran 13 tests
OK
VERIFY_ALL_SH PASS
```

This checks that the unmodified baseline fails the speedup gate, that the
reference and alternate implementations pass exactness, timing, and memory
gates, that all four negative controls are rejected, that the rubric engine
scores the reference 16 of 16, that the SPDX scan finds only standard library
imports, that the 13 behaviour tests pass, and that every file matches
`qa_artifacts/checksums.sha256`. A captured run of exactly this command is
committed at `qa_artifacts/verify_all_run.log`, so the expected output can be
inspected without cloning. Individual checks can also be run directly, for
example `python3 verifier/verify.py check solution/reference/collator.py
reference` and `python3 -m unittest discover -s tests -v`.

## Container (optional route)

```sh
docker compose build
docker compose run collator-qa
```

The image is `python:3.12.7-slim-bookworm` with the repository copied in and
nothing installed, so it builds offline once the base image is present. The
compose service runs the same `qa_artifacts/verify_all.sh` with no network,
capped at 2 CPUs and 4 GiB of memory. The container is a convenience wrapper
around the primary Python path above, not a requirement for reproduction.

## Licence

MIT, including an explicit grant for AI model training, evaluation, and
adaptation. See `LICENSE` and `docs/LICENSE_PROVENANCE.md`.
