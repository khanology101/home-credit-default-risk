import os
import sys
from pathlib import Path

import pytest

os.environ.setdefault("LLM_BACKEND", "none")  # no LLM in tests: the agent uses its fallback text
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def core():
    from api import core as c
    return c


@pytest.fixture
def applicant(core):
    """A synthetic applicant (made-up values) with every required input, in API form."""
    cat = core.CATEGORIES
    return {
        "EXT_SOURCE_2": 0.62, "AMT_INCOME_TOTAL": 180000, "AMT_CREDIT": 500000,
        "AMT_ANNUITY": 25000, "AMT_GOODS_PRICE": 450000,
        "NAME_CONTRACT_TYPE": cat["NAME_CONTRACT_TYPE"]["Cash loans"],
        "NAME_INCOME_TYPE": cat["NAME_INCOME_TYPE"]["Working"],
        "NAME_EDUCATION_TYPE": cat["NAME_EDUCATION_TYPE"]["Secondary / secondary special"],
        "NAME_HOUSING_TYPE": cat["NAME_HOUSING_TYPE"]["House / apartment"],
        "FLAG_OWN_CAR": cat["FLAG_OWN_CAR"]["N"], "FLAG_OWN_REALTY": cat["FLAG_OWN_REALTY"]["Y"],
    }


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from api.main import app
    return TestClient(app)
