import json
import sys
import uuid
from pathlib import Path

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import db.models as db_models
from config import settings

TEST_DATA_PATH = ROOT_DIR / "data" / "test_data_exhaustive.json"


def pytest_configure(config):
    """Register custom markers so `pytest -m skill` / `-m e2e` work and
    running the suite doesn't emit PytestUnknownMarkWarning. See
    tests/test_pipeline.py for what each group means."""
    config.addinivalue_line(
        "markers", "skill: skill-layer tests — no LLM, no network, deterministic, fast."
    )
    config.addinivalue_line(
        "markers", "e2e: full-pipeline tests through graph/nodes.py, slower."
    )


@pytest.fixture(scope="session")
def test_data() -> dict:
    with open(TEST_DATA_PATH, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture
def get_product(test_data):
    """Returns a lookup function: get_product("TEST-001") -> product dict."""
    by_id = {p["_test_id"]: p for p in test_data["test_products"]}

    def _get(test_id: str) -> dict:
        return by_id[test_id]

    return _get


@pytest.fixture
def unique_category():
    """A category unique to this test, so ChromaDB-backed memory tests never
    collide with leftover rows from other test runs against the same
    persisted store. Shared across test_pipeline.py / test_memory_loop.py;
    tests/test_preference_store.py keeps its own identical local copy
    (a local fixture of the same name overrides this one, harmlessly)."""
    return f"test-category-{uuid.uuid4().hex[:8]}"


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    """Point db.get_engine() at a throwaway SQLite file instead of the
    project's configured (and, in dev, unreachable) PostgreSQL DATABASE_URL.
    Without this, any test that reaches human_review_node spends real time
    retrying a refused TCP connection before save_enrichment_run's
    try/except swallows it and returns run_id=None — this fixture makes
    those tests both fast and able to assert a real run_id was persisted.
    get_engine() is a bare @lru_cache, so clearing it is enough for a new
    DATABASE_URL to take effect on the next get_session() call."""
    db_path = tmp_path / "test.db"
    monkeypatch.setattr(settings, "DATABASE_URL", f"sqlite:///{db_path}")
    db_models.get_engine.cache_clear()
    db_models.init_db()
    yield
    db_models.get_engine.cache_clear()
