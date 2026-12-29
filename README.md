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

## Verify everything offline

```sh
sh qa_artifacts/verify_all.sh
```

This checks that the unmodified baseline fails the speedup gate, that the
reference and alternate implementations pass exactness, timing, and memory
gates, that all four negative controls are rejected, that the rubric engine
scores the reference 16 of 16, that the SPDX scan finds only standard library
imports, and that every file matches `qa_artifacts/checksums.sha256`. It
exits 0 only when all of that holds.

## Container

```sh
docker compose build
docker compose run collator-qa
```

The image is `python:3.12.7-slim-bookworm` with the repository copied in and
nothing installed, so it builds offline once the base image is present. The
compose service runs the full verification with no network, capped at
2 CPUs and 4 GiB of memory.

## Licence

MIT, including an explicit grant for AI model training, evaluation, and
adaptation. See `LICENSE` and `docs/LICENSE_PROVENANCE.md`.
