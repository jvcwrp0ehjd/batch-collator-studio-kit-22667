# Trial protocol: isolated hint-free sandbox attempt

## How this trial was run, stated plainly

This is one recorded isolated attempt executed in a local sandbox. No
external model API was invoked for the trial and no model name is claimed
for it anywhere in this package. The record below is the objective
environment, round count, and tool execution trace, so the result can be
weighed for exactly what it is and re-scored with the same commands any
candidate submission faces.

- Environment: Linux x86_64 sandbox, Python 3.12.3, standard library only,
  no network access during scoring, nothing installed.
- Rounds: 1 recorded attempt. The implementation was written once, then
  scored once with each of the two commands in the trace below. There was
  no hint, feedback, or retry loop between writing and scoring.
- Allowed inputs: `instruction.md` and `docs/profiling_note.md` only.
- Excluded inputs: the `solution/` folder was not read before or during
  the attempt.

## Tool execution trace

1. Wrote `trial/trial_impl.py` from the two allowed inputs. It is a
   genuinely different implementation from both shipped solutions: bulk
   concatenation padding with a per call memo and list comprehension
   accumulation, where the reference uses slice assignment with a scaled
   row cache and `map` accumulation, and the alternate uses length ordered
   scattering with row grouping. File hashes differ across all three.
2. Ran `python3 verifier/verify.py check trial/trial_impl.py trial`.
   Verbatim output is in `trial/trial_output.txt`: exact and golden
   checksums match at the 64, 256, and 640 example scales, fresh batch
   exact, edge cases pass, impl_median_ms=48.662,
   oracle_median_ms=261.461, speedup=5.373, peak_memory_mib=2.638,
   `RESULT trial PASS`, exit code 0.
3. Ran `python3 verifier/rubric_engine.py trial/trial_impl.py`.
   Result: rubric 16 of 16, speedup 5.376, no blocking criterion
   triggered. The structured record is `trial/trial_score.json`.

## Reproducing the trial score

```sh
python3 verifier/verify.py check trial/trial_impl.py trial
python3 verifier/rubric_engine.py trial/trial_impl.py
```

Both commands need only Python 3.12 standard library and run offline.
Timing medians will vary slightly by machine; the exactness, golden
checksum, rubric, and blocking results are deterministic.
