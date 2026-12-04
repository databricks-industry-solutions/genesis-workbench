"""Codon Optimization (CodonFM / Encodon-5B) — app-side dispatcher + search.

Large-molecule BATCH workflow: dispatches the deployed `run_codon_optimization`
orchestrator job (serverless H100), pre-creates the MLflow run so the "Search Past
Runs" panel can find it, and reads back the optimized-CDS results table for the
View dialog.

Mirrors the genomics `variant_scoring` service (same MLflow tag convention +
string-typed Delta results), kept self-contained so large_molecule has no import
dependency on the genomics router/service.
"""

from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass

import mlflow
import pandas as pd
from genesis_workbench.models import set_mlflow_experiment
from genesis_workbench.workbench import UserInfo, execute_workflow

from app.services.databricks_links import job_run_url
from app.services.workbench import (
    execute_non_select_query,
    execute_select_query,
    get_job_id,
)

logger = logging.getLogger(__name__)

# Settings-table key holding the orchestrator job id (written by the
# register_codon_optimization job at deploy time).
_JOB_SETTING = "run_codon_optimization_job_id"


# ─── Search-results dataclass (shape matches the router's DBRunRow) ─────────


@dataclass(frozen=True)
class DBRun:
    run_id: str
    run_name: str
    experiment_name: str
    status: str
    progress: str
    start_time_ms: int | None
    detail: str
    run_url: str = ""


_PROGRESS_MAP = {
    "started": "🟩⬜⬜",
    "loading_model": "🟩🟩⬜",
    "optimizing": "🟩🟩⬜",
    "complete": "🟩🟩🟩",
    "failed": "🟥",
}


def _progress(status: str) -> str:
    return _PROGRESS_MAP.get(status, "⬜⬜⬜")


def _start_time_ms(v) -> int | None:
    try:
        if pd.isna(v):
            return None
        if hasattr(v, "value"):
            return int(v.value // 1_000_000)
        return int(v)
    except (ValueError, TypeError, AttributeError):
        return None


def _experiment_map() -> dict[str, str]:
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_tracking_uri("databricks")
    experiments = mlflow.search_experiments(
        filter_string="tags.used_by_genesis_workbench='yes'"
    )
    return {e.experiment_id: e.name.split("/")[-1] for e in experiments}


def _search(user_email: str, by: str, text: str, detail_col: str) -> list[DBRun]:
    """MLflow-runs search filtered to this feature's tag for the requesting
    user. `detail_col` is the workflow param surfaced in the UI table."""
    exp_map = _experiment_map()
    if not exp_map:
        return []

    if by == "experiment_name":
        needle = text.upper()
        exp_map = {
            eid: name for eid, name in exp_map.items() if needle in name.upper()
        }
        if not exp_map:
            return []

    runs = mlflow.search_runs(
        filter_string=(
            "tags.feature='codon_optimization' AND "
            f"tags.created_by='{user_email}' AND "
            "tags.origin='genesis_workbench'"
        ),
        experiment_ids=list(exp_map.keys()),
    )
    if runs.empty:
        return []

    if by == "run_name":
        runs = runs[
            runs["tags.mlflow.runName"].astype(str).str.contains(text, case=False, na=False)
        ]
        if runs.empty:
            return []

    runs["experiment_name"] = runs["experiment_id"].map(exp_map)
    job_id = get_job_id(_JOB_SETTING)
    out: list[DBRun] = []
    for _, r in runs.iterrows():
        status = str(r.get("tags.job_status", "") or "")
        detail = str(r.get(detail_col, "") or "")
        job_run_id = str(r.get("tags.job_run_id", "") or "")
        out.append(
            DBRun(
                run_id=str(r.get("run_id", "")),
                run_name=str(r.get("tags.mlflow.runName", "") or ""),
                experiment_name=str(r.get("experiment_name", "") or ""),
                status=status,
                progress=_progress(status),
                start_time_ms=_start_time_ms(r.get("start_time")),
                detail=detail,
                run_url=job_run_url(job_id, job_run_id),
            )
        )
    return out


# ─── Dispatch / search / results ───────────────────────────────────────────


def start_codon_optimization(
    user_info: UserInfo,
    input_table: str,
    output_table: str,
    host: str,
    host_weight: float,
    mlflow_experiment_name: str,
    mlflow_run_name: str,
) -> int:
    """Dispatch the CodonFM codon-optimization job. `input_table` may be blank —
    the orchestrator then optimizes its built-in demo protein (a VHH)."""
    experiment = set_mlflow_experiment(
        experiment_tag=mlflow_experiment_name,
        user_email=user_info.user_email,
        host=None,
        token=None,
    )
    with mlflow.start_run(
        run_name=mlflow_run_name, experiment_id=experiment.experiment_id
    ) as run:
        mlflow_run_id = run.info.run_id
        mlflow.log_param("input_table", input_table)
        mlflow.log_param("host", host)
        mlflow.log_param("host_weight", host_weight)
        if output_table:
            mlflow.log_param("output_table", output_table)
        job_run_id = execute_workflow(
            job_id=get_job_id(_JOB_SETTING),
            params={
                "input_table": input_table,
                "output_table": output_table,
                "host": host,
                "host_weight": str(host_weight),
                "run_id": mlflow_run_id,
                "user_email": user_info.user_email,
            },
        )
        mlflow.set_tag("origin", "genesis_workbench")
        mlflow.set_tag("feature", "codon_optimization")
        mlflow.set_tag("run_name", mlflow_run_name)
        mlflow.set_tag("created_by", user_info.user_email)
        mlflow.set_tag("job_run_id", job_run_id)
        mlflow.set_tag("job_status", "started")
    return int(job_run_id)


def search_codon_optimization(user_email: str, by: str, text: str) -> list[DBRun]:
    return _search(user_email, by, text, "params.input_table")


# Numeric result columns (string-typed in the Delta table via `.astype(str)`).
_NUM_COLS = (
    "n_codons",
    "n_changed",
    "pll_naive",
    "pll_optimized",
    "pll_gain",
    "seq_likelihood_naive",
    "seq_likelihood_optimized",
    "gc_naive",
    "gc_optimized",
    "host_weight",
    "cai_naive",
    "cai_optimized",
    "cai_gain",
)
_STR_COLS = ("id", "host", "protein_preserved", "naive_cds", "optimized_cds", "error")


def pull_codon_optimization_results(run_id: str) -> pd.DataFrame:
    """Optimized proteins for the View dialog, ranked by PLL gain (desc). The
    orchestrator records the destination table in the `output_table` tag; fall
    back to the default results table for older runs. The Delta table is
    string-typed, so numeric columns are CAST with non-numeric sentinels
    ('nan'/'none'/'') mapped to NULL first (error rows sort LAST, not first —
    a bare CAST('nan' AS DOUBLE) yields NaN, which Spark treats as greatest).
    Columns absent for a given run (e.g. no error rows → no `error` column) are
    synthesized as NULL so the response model always has every field."""
    catalog = os.environ["CORE_CATALOG_NAME"]
    schema = os.environ["CORE_SCHEMA_NAME"]
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_tracking_uri("databricks")
    run = mlflow.get_run(run_id)
    table = run.data.tags.get("output_table") or run.data.params.get("output_table")
    if not table:
        table = f"{catalog}.{schema}.codon_optimization_results"

    try:
        cols_df = execute_select_query(f"DESCRIBE {table}")
        present = set(cols_df["col_name"].tolist()) if "col_name" in cols_df.columns else set()
    except Exception:
        present = set()

    _num = lambda c: (
        f"CASE WHEN lower({c}) IN ('nan','none','') THEN NULL ELSE CAST({c} AS DOUBLE) END"
        f" AS {c}"
    )
    # `error` only exists when at least one row failed; a clean run's table omits
    # it. When DESCRIBE succeeded we trust `present`; when it failed (empty) we
    # select the guaranteed columns raw but synthesize the optional `error`.
    _OPTIONAL = {"error"}

    def _raw_ok(c: str) -> bool:
        if present:
            return c in present
        return c not in _OPTIONAL

    selects: list[str] = []
    for c in _STR_COLS:
        selects.append(c if _raw_ok(c) else f"CAST(NULL AS STRING) AS {c}")
    for c in _NUM_COLS:
        selects.append(_num(c) if _raw_ok(c) else f"CAST(NULL AS DOUBLE) AS {c}")

    order = "ORDER BY pll_gain DESC NULLS LAST" if (not present or "pll_gain" in present) else ""
    query = f"SELECT {', '.join(selects)} FROM {table} {order}".strip()
    return execute_select_query(query)


# ─── "Pick a prior design run" → input table (Workbench output→input) ────────
# Antibody Design and Guided Enzyme Optimization both log a reward-ranked
# `results/reward_trajectory.csv` (candidate_id + designed_sequence + a
# composite_reward) — the same designed sequences the result viewer renders. We
# read that, take the best distinct candidates, and materialize a
# `{id, protein_sequence}` table that becomes codon-optimization's input_table.
# Keeps the orchestrator contract unchanged (it still reads a table).

# Feature tag per source (matches each flow's MLflow run tags).
_DESIGN_FEATURE = {"antibody": "antibody_design", "enzyme": "enzyme_optimization"}
# Cap how many designed candidates one pick pulls in (the user can re-pick a
# different run; most runs surface a small top-K anyway).
_MAX_DESIGN_SEQS = 25


def list_design_runs(source: str, user_email: str) -> list[dict]:
    """Completed (`job_status='complete'`) Antibody Design / Enzyme Optimization
    runs for the requesting user — the codon-optimization input picker."""
    feature = _DESIGN_FEATURE.get(source)
    if not feature:
        return []
    exp_map = _experiment_map()
    if not exp_map:
        return []
    runs = mlflow.search_runs(
        filter_string=(
            f"tags.feature='{feature}' AND "
            "tags.job_status='complete' AND "
            f"tags.created_by='{user_email}' AND "
            "tags.origin='genesis_workbench'"
        ),
        experiment_ids=list(exp_map.keys()),
    )
    if runs.empty:
        return []
    runs["experiment_name"] = runs["experiment_id"].map(exp_map)
    return [
        {
            "run_id": str(r.get("run_id", "")),
            "run_name": str(r.get("tags.mlflow.runName", "") or ""),
            "experiment_name": str(r.get("experiment_name", "") or ""),
            "start_time_ms": _start_time_ms(r.get("start_time")),
        }
        for _, r in runs.iterrows()
    ]


def _load_trajectory_csv(run_id: str) -> pd.DataFrame:
    """Download a design run's `results/reward_trajectory.csv` (logged by both
    the antibody and enzyme orchestrators). Empty frame if absent."""
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_tracking_uri("databricks")
    client = mlflow.tracking.MlflowClient()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            local = client.download_artifacts(
                run_id, "results/reward_trajectory.csv", dst_path=tmp
            )
            return pd.read_csv(local)
        except Exception as e:  # noqa: BLE001
            logger.warning("No reward_trajectory.csv for run %s: %s", run_id, e)
            return pd.DataFrame()


def load_designed_sequences(source: str, run_id: str) -> list[dict]:
    """Best distinct designed protein sequences from a design run, reward-ranked,
    as `[{"id": candidate_id, "protein_sequence": designed_sequence}]`."""
    df = _load_trajectory_csv(run_id)
    if df.empty or "candidate_id" not in df.columns or "designed_sequence" not in df.columns:
        return []
    if "composite_reward" in df.columns:
        df = df.sort_values("composite_reward", ascending=False)
    out: list[dict] = []
    seen: set[str] = set()
    for _, r in df.iterrows():
        cid = str(r.get("candidate_id", "")).strip()
        seq = str(r.get("designed_sequence", "")).strip().upper()
        if not cid or not seq or seq == "NAN" or cid in seen:
            continue
        seen.add(cid)
        out.append({"id": cid, "protein_sequence": seq})
        if len(out) >= _MAX_DESIGN_SEQS:
            break
    return out


def materialize_design_run(source: str, run_id: str) -> dict:
    """Read a design run's best designed sequences and write them to a
    `{id, protein_sequence}` UC table (deterministic name, CREATE OR REPLACE) so
    the picker can set it as codon-optimization's input_table. Returns
    `{table, n, proteins}`."""
    proteins = load_designed_sequences(source, run_id)
    if not proteins:
        raise ValueError(
            "No designed sequences found in this run's results "
            "(expected results/reward_trajectory.csv with candidate_id + designed_sequence)."
        )
    catalog = os.environ["CORE_CATALOG_NAME"]
    schema = os.environ["CORE_SCHEMA_NAME"]
    safe = "".join(c for c in str(run_id) if c.isalnum())[:12]
    table = f"{catalog}.{schema}.codon_opt_input_{source}_{safe}"

    def _esc(s: str) -> str:
        return str(s).replace("'", "''")

    values = ", ".join(
        f"('{_esc(p['id'])}', '{_esc(p['protein_sequence'])}')" for p in proteins
    )
    execute_non_select_query(
        f"CREATE OR REPLACE TABLE {table} AS "
        f"SELECT * FROM (VALUES {values}) AS t(id, protein_sequence)"
    )
    return {"table": table, "n": len(proteins), "proteins": proteins}
