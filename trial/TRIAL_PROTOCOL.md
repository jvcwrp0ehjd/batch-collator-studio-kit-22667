# Trial protocol and model identity

## Model identity, stated plainly

The trial was run by Muse Spark 1.3 from the Meta Muse model family, which is
the model operating this authoring worker. It is not a run of an external
third party model, and no external model result is claimed anywhere in this
package. The identity is recorded exactly so the trial can be weighed for
what it is: an isolated attempt by the authoring model, scored by the same
independent verifier and rubric engine that grade any candidate.

## Isolation protocol

1. The trial implementation in `trial/trial_impl.py` was written from
   `instruction.md` and `docs/profiling_note.md` only, without reading the
   `solution/` folder.
2. It is a genuinely different implementation from both shipped solutions:
   bulk concatenation padding with a per call memo and list comprehension
   accumulation, where the reference uses slice assignment with a scaled row
   cache and `map` accumulation, and the alternate uses length ordered
   scattering with row grouping. File hashes differ across all three.
3. It was scored by `python3 verifier/verify.py check trial/trial_impl.py
   trial` and by `python3 verifier/rubric_engine.py trial/trial_impl.py`,
   the same commands a candidate submission faces. Full output is in
   `trial/trial_output.txt` and the score record is `trial/trial_score.json`.
4. Result: verifier PASS, speedup 5.373 against the oracle median in the
   same process, peak memory 2.638 MiB, rubric 16 of 16, no blocking
   criterion triggered.

## Reproducing the trial score

```sh
python3 verifier/verify.py check trial/trial_impl.py trial
python3 verifier/rubric_engine.py trial/trial_impl.py
```

Both commands need only Python 3.12 standard library and run offline.
