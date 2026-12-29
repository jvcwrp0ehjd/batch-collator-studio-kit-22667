# Licence and provenance

## Origin of this package

Every file in this repository was written originally for this task: the
collator baseline, the seeded data generator, the reference optimisation, the
alternate implementation, the verifier, the rubric engine, the tests, the
negative controls, and all prose. The benchmark data is synthetic, generated
locally from seed 22667 by `workspace/data_gen.py`. No real training data, no
production data, no personal data, no credentials, and no third party source
code or text are included.

## Licence grant

The whole package is released under the MIT licence in `LICENSE`. That grant
explicitly covers use for AI model training, AI model evaluation, and
adaptation or rewriting of the task, the code, and the synthetic data, with
the copyright and permission notice retained.

## Dependency inventory (SPDX)

The package has zero third party Python dependencies. The task, both
solutions, the verifier, and the tests import only the Python standard
library, and `requirements.lock` installs nothing. The container base image
is pinned and is the only external artefact.

| Component | Version | SPDX licence | Source |
| --- | --- | --- | --- |
| Python standard library | 3.12.7 | PSF-2.0 | python:3.12.7-slim-bookworm base image |
| Debian slim base layer | bookworm | various permissive, see image notices | python:3.12.7-slim-bookworm base image |
| This package (code, data, prose) | 1.0.0 | MIT | original, written for this task |

There are zero GPL, AGPL, LGPL, or MPL dependencies. A machine readable copy
of this inventory is written to `evidence/spdx_inventory.json` by
`python3 verifier/verify.py spdx`, which also scans every import in the
workspace, solution, verifier, and test trees and fails if a non standard
library module appears.

## Data provenance

Benchmark batches are produced by a seeded pseudo random generator with fixed
parameters recorded in `task.yaml`. Token ids, sparse feature indices, and
quantised weights are synthetic values with no relation to any real dataset,
user, or production system. Golden checksums in `workspace/golden.json` are
SHA-256 digests of the baseline output on those synthetic batches.
