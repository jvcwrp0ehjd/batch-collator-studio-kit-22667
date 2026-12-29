"""Static verification of the container configuration.

The authoring sandbox has no container runtime, so this script verifies
everything about the Dockerfile and docker-compose.yml that can be checked
without one: the base image is pinned, nothing is installed, every copied
path exists, the compose command target exists, resource caps are set, and
the network is disabled. It exits 0 only when all checks pass.
"""

import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent


def main():
    """Run the static container checks and print one line per check."""
    dockerfile = (ROOT / "Dockerfile").read_text()
    compose = (ROOT / "docker-compose.yml").read_text()
    checks = [
        (
            "base image pinned to python:3.12.7-slim-bookworm",
            "FROM python:3.12.7-slim-bookworm" in dockerfile,
        ),
        (
            "no package installation in Dockerfile",
            "pip install" not in dockerfile and "apt-get" not in dockerfile,
        ),
        (
            "repository copied into image",
            "COPY . /app" in dockerfile,
        ),
        (
            "default command target exists",
            (ROOT / "verifier" / "verify.py").exists(),
        ),
        (
            "compose builds from local Dockerfile",
            "build: ." in compose,
        ),
        (
            "compose command target exists",
            (ROOT / "qa_artifacts" / "verify_all.sh").exists()
            and "qa_artifacts/verify_all.sh" in compose,
        ),
        (
            "compose disables network",
            "network_mode: none" in compose,
        ),
        (
            "compose caps cpus at 2 and memory at 4g",
            "cpus: 2.0" in compose and "mem_limit: 4g" in compose,
        ),
        (
            "requirements.lock installs nothing",
            all(
                not line.strip() or line.strip().startswith("#")
                for line in (ROOT / "requirements.lock").read_text().splitlines()
            ),
        ),
    ]
    all_ok = True
    for name, ok in checks:
        print("%s %s" % ("PASS" if ok else "FAIL", name))
        all_ok = all_ok and ok
    print("CONTAINER_STATIC_CHECK %s" % ("PASS" if all_ok else "FAIL"))
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
