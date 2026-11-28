"""Write the record-usage branch's records that ``test_trial_relay`` compares byte for byte.

``test_the_new_fields_at_their_defaults_keep_record_usages_records`` checks that a config
setting none of the fields added after the record-usage branch (28c74cff) records every
call, and writes full mode's outcome.json, as that branch's code did. This script made its
two fixtures, beside it, by running the test's own calls (``_recorded_calls``, under the
test's frozen relay clock) on 28c74cff's package source:

- ``records.jsonl``: each call's record as the relay serializes it, one per line;
- ``outcome.json``: the outcome.json full mode writes, every key but Inspect's ``events``.

Run it from the repository root, with a copy of 28c74cff's ``src`` first on the path::

    git worktree add /path/to/record-usage 28c74cff
    PYTHONPATH=/path/to/record-usage/src uv run python tests/fixtures/record_usage/generate.py

It refuses to run on any other package source than that branch's.
"""

from __future__ import annotations

import asyncio
import importlib
import sys
import tempfile
from pathlib import Path

import pytest

HERE = Path(__file__).parent
ROOT = HERE.parents[2]


def main() -> None:
    """Run the test's calls on the package source first on the path; write both fixtures."""
    sys.path.append(str(ROOT))
    relay = importlib.import_module("harbor_sandbox_agent_proxy.relay")
    if "transport_failure" in relay.RelayCall.model_fields:
        raise SystemExit(
            f"{relay.__file__} is not the record-usage branch's code (28c74cff): its "
            + "RelayCall has fields that branch's has not"
        )
    tests = importlib.import_module("tests.test_trial_relay")
    patch = pytest.MonkeyPatch()
    try:
        tests._freeze_relay_clock(patch)
        with tempfile.TemporaryDirectory() as scratch:
            records, outcome = asyncio.run(tests._recorded_calls(Path(scratch)))
    finally:
        patch.undo()
    (HERE / "records.jsonl").write_text(records, encoding="utf-8")
    (HERE / "outcome.json").write_text(outcome, encoding="utf-8")
    print(f"wrote {HERE} from {relay.__file__}")


if __name__ == "__main__":
    main()
