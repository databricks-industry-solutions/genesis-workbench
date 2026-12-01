"""Regression: Genomics "Search Past Runs" by run name must treat the typed
text as a literal, case-insensitive substring — punctuation such as `.`,
`(`, `[` must not be interpreted as regex syntax.

Runs the real `_search` (via `search_gwas`) and real Pandas filtering; only
the MLflow tracking calls and the settings-table job-id lookup are faked.
"""
import sys
from pathlib import Path

import pandas as pd
import pytest

_BACKEND = Path(__file__).resolve().parents[1]
_LIBRARY_SRC = _BACKEND.parents[1] / "library" / "genesis_workbench" / "src"
sys.path.insert(0, str(_BACKEND))
sys.path.insert(0, str(_LIBRARY_SRC))

from app.services import genomics  # noqa: E402

RUN_NAMES = [
    "RNA cohort.v1 pilot",
    "RNA cohortXv1 pilot",
    "BRCA1 (pilot) [A]",
    "BRCA1 pilot",
]


class _Experiment:
    def __init__(self, experiment_id: str, name: str):
        self.experiment_id = experiment_id
        self.name = name


@pytest.fixture
def fake_mlflow(monkeypatch):
    """Controlled MLflow responses; no workspace calls leave the process."""
    monkeypatch.setattr(genomics.mlflow, "set_registry_uri", lambda *_a, **_k: None)
    monkeypatch.setattr(genomics.mlflow, "set_tracking_uri", lambda *_a, **_k: None)
    monkeypatch.setattr(
        genomics.mlflow,
        "search_experiments",
        lambda **_k: [_Experiment("1", "/Users/someone@example.com/gwas_pilot")],
    )
    monkeypatch.setattr(
        genomics.mlflow,
        "search_runs",
        lambda **_k: pd.DataFrame(
            {
                "run_id": [f"run-{i}" for i in range(len(RUN_NAMES))],
                "experiment_id": ["1"] * len(RUN_NAMES),
                "tags.mlflow.runName": RUN_NAMES,
                "tags.job_status": ["gwas_complete"] * len(RUN_NAMES),
                "tags.job_run_id": [""] * len(RUN_NAMES),
                "params.vcf_path": ["/Volumes/x/y.vcf"] * len(RUN_NAMES),
                "start_time": [pd.NaT] * len(RUN_NAMES),
            }
        ),
    )
    monkeypatch.setattr(genomics, "get_job_id", lambda _key: "")


@pytest.mark.parametrize(
    "query, expected",
    [
        ("cohort.v1", ["RNA cohort.v1 pilot"]),
        ("brca1 (PILOT)", ["BRCA1 (pilot) [A]"]),
        ("[", ["BRCA1 (pilot) [A]"]),
        ("unmatched", []),
    ],
    ids=["dot", "parens-mixed-case", "open-bracket", "unmatched"],
)
def test_run_name_search_is_literal_case_insensitive(fake_mlflow, query, expected):
    runs = genomics.search_gwas("someone@example.com", "run_name", query)
    assert [r.run_name for r in runs] == expected
