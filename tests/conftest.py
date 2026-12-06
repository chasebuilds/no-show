import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))

from no_show.analysis import analyze  # noqa: E402
from no_show.loader import load_dataset  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def demo_ds():
    return load_dataset(ROOT / "examples" / "demo")


@pytest.fixture(scope="session")
def demo_an(demo_ds):
    return analyze(demo_ds, demo_ds.policy.as_of)
