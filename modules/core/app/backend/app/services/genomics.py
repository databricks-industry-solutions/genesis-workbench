"""Genomics — async-job dispatchers + MLflow result loaders for the
four workflows (Variant Calling / GWAS / VCF Ingestion / Variant Annotation).

Each workflow follows the AlphaFold2 pattern: dispatch a Databricks job
via job_id sourced from env, pre-create the MLflow run, search past runs
by run-name or experiment-name, and load results from Delta tables on
demand."""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Any

import mlflow
import pandas as pd
from genesis_workbench.models import set_mlflow_experiment
from genesis_workbench.workbench import UserInfo, execute_workflow
from mlflow.tracking import MlflowClient

from app.services.databricks_links import job_run_url
from app.services.workbench import execute_select_query, get_job_id

logger = logging.getLogger(__name__)


# ─── Common search-results dataclass ──────────────────────────────────────


@dataclass(frozen=True)
class DBRun:
    run_id: str
    run_name: str
    experiment_name: str
    status: str
    progress: str
    start_time_ms: int | None
    # Extra workflow-specific cell — fastq_r1 / vcf_path / variants_table.
    detail: str
    # Workspace UI URL for the dispatched job's run page. Empty when the
    # job_run_id tag is missing or the deploy didn't expose the orchestrator
    # job-id env var (in which case the frontend renders the name as text).
    run_url: str = ""


# MLflow feature tag → settings-table key holding the orchestrator job id
# used to dispatch that feature's runs. Lookup is per-row so we can build
# a working "Open in workspace" link for every search hit.
_FEATURE_TO_JOB_SETTING: dict[str, str] = {
    "gwas_alignment": "parabricks_alignment_job_id",
    "gwas": "gwas_analysis_job_id",
    "vcf_ingestion": "vcf_ingestion_job_id",
    "variant_annotation": "variant_annotation_job_id",
    "variant_scoring": "run_variant_scoring_job_id",
}


_IN_PROGRESS = {"started", "phenotype_prepared", "loading_model", "scoring"}
_COMPLETE = {
    "alignment_complete",
    "gwas_complete",
    "ingestion_complete",
    "annotation_complete",
    "complete",
}
_FAILED = {"failed"}

_PROGRESS_MAP = {
    "started": "🟩⬜⬜",
    "phenotype_prepared": "🟩🟩⬜",
    "loading_model": "🟩🟩⬜",
    "scoring": "🟩🟩⬜",
    "alignment_complete": "🟩🟩🟩",
    "gwas_complete": "🟩🟩🟩",
    "ingestion_complete": "🟩🟩🟩",
    "annotation_complete": "🟩🟩🟩",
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


def _search(
    feature: str,
    user_email: str,
    by: str,
    text: str,
    detail_col: str,
) -> list[DBRun]:
    """Generic MLflow-runs search filtered to a Genomics feature
    tag for the requesting user. `detail_col` is the workflow-specific
    parameter we surface in the UI table (e.g. `params.fastq_r1`)."""
    exp_map = _experiment_map()
    if not exp_map:
        return []

    if by == "experiment_name":
        needle = text.upper()
        exp_map = {
            eid: name for eid, name in exp_map.items()
            if needle in name.upper()
        }
        if not exp_map:
            return []

    runs = mlflow.search_runs(
        filter_string=(
            f"tags.feature='{feature}' AND "
            f"tags.created_by='{user_email}' AND "
            f"tags.origin='genesis_workbench'"
        ),
        experiment_ids=list(exp_map.keys()),
    )
    if runs.empty:
        return []

    if by == "run_name":
        runs = runs[
            runs["tags.mlflow.runName"].astype(str).str.contains(text, case=False, na=False, regex=False)
        ]
        if runs.empty:
            return []

    runs["experiment_name"] = runs["experiment_id"].map(exp_map)
    job_setting = _FEATURE_TO_JOB_SETTING.get(feature, "")
    job_id = get_job_id(job_setting) if job_setting else ""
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


# ─── Variant Calling (Parabricks alignment) ────────────────────────────────


def start_parabricks_alignment(
    user_info: UserInfo,
    fastq_r1: str,
    fastq_r2: str,
    reference_genome_path: str,
    output_volume_path: str,
    mlflow_experiment_name: str,
    mlflow_run_name: str,
) -> int:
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
        mlflow.log_param("fastq_r1", fastq_r1)
        mlflow.log_param("fastq_r2", fastq_r2)
        mlflow.log_param("reference_genome", reference_genome_path)
        # Record the VCF this run will produce so the GWAS / VCF-Ingestion pickers can chain
        # onto it (list_successful_variant_calling exposes params.output_vcf). The container
        # writes to this exact path — keep in sync with run_alignment.py's OUT_VCF
        # ({OUTPUT_VOLUME}/alignment/{MLFLOW_RUN_ID}/germline.vcf).
        mlflow.log_param(
            "output_vcf", f"{output_volume_path}/alignment/{mlflow_run_id}/germline.vcf"
        )
        # run_germline is an ai_runtime_task, which can't receive these run-now job_parameters as
        # env vars. The job's write_pb_config notebook task bridges them into the shared UC-Volume
        # inbox the container reads (keyed by {{job.run_id}}); see parabricks_alignment.job.yml.
        job_run_id = execute_workflow(
            job_id=get_job_id("parabricks_alignment_job_id"),
            params={
                "catalog": os.environ["CORE_CATALOG_NAME"],
                "schema": os.environ["CORE_SCHEMA_NAME"],
                "fastq_r1": fastq_r1,
                "fastq_r2": fastq_r2,
                "reference_genome_path": reference_genome_path,
                "output_volume_path": output_volume_path,
                "mlflow_run_id": mlflow_run_id,
                "user_email": user_info.user_email,
            },
        )
        mlflow.set_tag("origin", "genesis_workbench")
        mlflow.set_tag("feature", "gwas_alignment")
        mlflow.set_tag("created_by", user_info.user_email)
        mlflow.set_tag("job_run_id", job_run_id)
        mlflow.set_tag("job_status", "started")
    return int(job_run_id)


def search_variant_calling(user_email: str, by: str, text: str) -> list[DBRun]:
    return _search("gwas_alignment", user_email, by, text, "params.fastq_r1")


def list_successful_variant_calling(user_email: str) -> list[dict]:
    """Picker rows for the GWAS form. Each row exposes the output VCF that
    GWAS will consume next."""
    exp_map = _experiment_map()
    if not exp_map:
        return []
    runs = mlflow.search_runs(
        filter_string=(
            "tags.feature='gwas_alignment' AND "
            "tags.job_status='alignment_complete' AND "
            f"tags.created_by='{user_email}' AND "
            "tags.origin='genesis_workbench'"
        ),
        experiment_ids=list(exp_map.keys()),
    )
    if runs.empty:
        return []
    runs["experiment_name"] = runs["experiment_id"].map(exp_map)
    # Default output volume the Variant Calling form uses — lets us reconstruct the output VCF
    # path for runs dispatched before output_vcf was logged (the container always writes to
    # {output_volume}/alignment/{mlflow_run_id}/germline.vcf; see run_alignment.py OUT_VCF).
    default_out_vol = (
        f"/Volumes/{os.environ['CORE_CATALOG_NAME']}/{os.environ['CORE_SCHEMA_NAME']}/gwas_data"
    )
    rows: list[dict] = []
    for _, r in runs.iterrows():
        run_id = str(r.get("run_id", "") or "")
        output_vcf = str(r.get("params.output_vcf", "") or "")
        if not output_vcf and run_id:
            output_vcf = f"{default_out_vol}/alignment/{run_id}/germline.vcf"
        rows.append(
            {
                "run_id": run_id,
                "run_name": str(r.get("tags.mlflow.runName", "") or ""),
                "experiment_name": str(r.get("experiment_name", "") or ""),
                "output_vcf": output_vcf,
                "start_time_ms": _start_time_ms(r.get("start_time")),
            }
        )
    return rows


# ─── GWAS ───────────────────────────────────────────────────────────────────


def start_gwas_analysis(
    user_info: UserInfo,
    vcf_path: str,
    phenotype_path: str,
    phenotype_column: str,
    contigs: str,
    hwe_cutoff: str,
    pvalue_threshold: str,
    mlflow_experiment_name: str,
    mlflow_run_name: str,
) -> int:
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
        mlflow.log_param("vcf_path", vcf_path)
        mlflow.log_param("phenotype_path", phenotype_path)
        mlflow.log_param("phenotype_column", phenotype_column)
        mlflow.log_param("contigs", contigs)
        mlflow.log_param("hwe_cutoff", hwe_cutoff)
        job_run_id = execute_workflow(
            job_id=get_job_id("gwas_analysis_job_id"),
            params={
                "catalog": os.environ["CORE_CATALOG_NAME"],
                "schema": os.environ["CORE_SCHEMA_NAME"],
                "vcf_path": vcf_path,
                "phenotype_path": phenotype_path,
                "phenotype_column": phenotype_column,
                "contigs": contigs,
                "hwe_cutoff": hwe_cutoff,
                "pvalue_threshold": pvalue_threshold,
                "mlflow_run_id": mlflow_run_id,
                "user_email": user_info.user_email,
            },
        )
        mlflow.set_tag("origin", "genesis_workbench")
        mlflow.set_tag("feature", "gwas")
        mlflow.set_tag("created_by", user_info.user_email)
        mlflow.set_tag("job_run_id", job_run_id)
        mlflow.set_tag("job_status", "started")
    return int(job_run_id)


def search_gwas(user_email: str, by: str, text: str) -> list[DBRun]:
    return _search("gwas", user_email, by, text, "params.vcf_path")


def pull_gwas_results(run_id: str) -> pd.DataFrame:
    """Top 10k variants by pvalue from the per-run `gwas_results_<run_id>`
    Delta table."""
    catalog = os.environ["CORE_CATALOG_NAME"]
    schema = os.environ["CORE_SCHEMA_NAME"]
    table = f"gwas_results_{run_id.replace('-', '_')}"
    fq = f"{catalog}.{schema}.{table}"
    try:
        execute_select_query(f"DESCRIBE {fq}")
    except Exception as e:
        logger.info("gwas results table %s not found: %s", fq, e)
        return pd.DataFrame()
    query = (
        f"SELECT contigName, start, pvalue, referenceAllele, alternateAlleles, "
        f"effect, phenotype, "
        f"CASE WHEN pvalue IS NOT NULL AND pvalue > 0 THEN -log(10, pvalue) "
        f"ELSE NULL END as neg_log_pval "
        f"FROM {fq} WHERE pvalue IS NOT NULL "
        f"ORDER BY pvalue ASC LIMIT 10000"
    )
    return execute_select_query(query)


# ─── VCF Ingestion ─────────────────────────────────────────────────────────


def start_vcf_ingestion(
    user_info: UserInfo,
    vcf_path: str,
    output_table_name: str,
    mlflow_experiment_name: str,
    mlflow_run_name: str,
) -> int:
    experiment = set_mlflow_experiment(
        experiment_tag=mlflow_experiment_name,
        user_email=user_info.user_email,
        host=None,
        token=None,
    )
    catalog = os.environ["CORE_CATALOG_NAME"]
    schema = os.environ["CORE_SCHEMA_NAME"]
    with mlflow.start_run(
        run_name=mlflow_run_name, experiment_id=experiment.experiment_id
    ) as run:
        mlflow_run_id = run.info.run_id
        mlflow.log_param("vcf_path", vcf_path)
        mlflow.log_param("output_table_name", output_table_name)
        job_run_id = execute_workflow(
            job_id=get_job_id("vcf_ingestion_job_id"),
            params={
                "catalog": catalog,
                "schema": schema,
                "sql_warehouse_id": os.environ["SQL_WAREHOUSE"],
                "vcf_path": vcf_path,
                "output_table_name": output_table_name,
                "mlflow_run_id": mlflow_run_id,
                "user_email": user_info.user_email,
            },
        )
        mlflow.set_tag("origin", "genesis_workbench")
        mlflow.set_tag("feature", "vcf_ingestion")
        mlflow.set_tag("created_by", user_info.user_email)
        mlflow.set_tag("job_run_id", job_run_id)
        mlflow.set_tag("job_status", "started")
        mlflow.set_tag("output_table", f"{catalog}.{schema}.{output_table_name}")
    return int(job_run_id)


def search_vcf_ingestion(user_email: str, by: str, text: str) -> list[DBRun]:
    return _search("vcf_ingestion", user_email, by, text, "params.vcf_path")


def list_successful_vcf_ingestion(user_email: str) -> list[dict]:
    """Picker rows for the Variant Annotation form."""
    exp_map = _experiment_map()
    if not exp_map:
        return []
    runs = mlflow.search_runs(
        filter_string=(
            "tags.feature='vcf_ingestion' AND "
            "tags.job_status='ingestion_complete' AND "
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
            "output_table": str(r.get("tags.output_table", "") or ""),
            "start_time_ms": _start_time_ms(r.get("start_time")),
        }
        for _, r in runs.iterrows()
    ]


# ─── Variant Annotation ────────────────────────────────────────────────────


def start_variant_annotation(
    user_info: UserInfo,
    variants_table: str,
    gene_regions: str,
    pathogenic_vcf_path: str,
    mlflow_experiment_name: str,
    mlflow_run_name: str,
    gene_panel_mode: str = "custom",
) -> int:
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
        mlflow.log_param("variants_table", variants_table)
        mlflow.log_param("gene_panel_mode", gene_panel_mode)
        if gene_panel_mode != "acmg":
            mlflow.log_param("gene_regions", gene_regions)
        job_run_id = execute_workflow(
            job_id=get_job_id("variant_annotation_job_id"),
            params={
                "catalog": os.environ["CORE_CATALOG_NAME"],
                "schema": os.environ["CORE_SCHEMA_NAME"],
                "sql_warehouse_id": os.environ["SQL_WAREHOUSE"],
                "variants_table": variants_table,
                "gene_regions": gene_regions,
                "gene_panel_mode": gene_panel_mode,
                "pathogenic_vcf_path": pathogenic_vcf_path,
                "mlflow_run_id": mlflow_run_id,
                "run_name": mlflow_run_name,
                "user_email": user_info.user_email,
            },
        )
        mlflow.set_tag("origin", "genesis_workbench")
        mlflow.set_tag("feature", "variant_annotation")
        mlflow.set_tag("run_name", mlflow_run_name)
        mlflow.set_tag("created_by", user_info.user_email)
        mlflow.set_tag("job_run_id", job_run_id)
        mlflow.set_tag("job_status", "started")
    return int(job_run_id)


def search_variant_annotation(user_email: str, by: str, text: str) -> list[DBRun]:
    return _search("variant_annotation", user_email, by, text, "params.variants_table")


def list_successful_variant_annotation(user_email: str) -> list[dict]:
    """Picker rows for the Variant Scoring form. Exposes each completed
    annotation run's *input* variants table (the full chrom/pos/ref/alt set it
    annotated) — the natural scoring input: annotation flags the known-
    pathogenic variants, scoring then adds CodonFM impact for the novel / VUS /
    synonymous ones annotation can't call. (Output→input composability.)"""
    exp_map = _experiment_map()
    if not exp_map:
        return []
    runs = mlflow.search_runs(
        filter_string=(
            "tags.feature='variant_annotation' AND "
            "tags.job_status='annotation_complete' AND "
            f"tags.created_by='{user_email}' AND "
            "tags.origin='genesis_workbench'"
        ),
        experiment_ids=list(exp_map.keys()),
    )
    if runs.empty or "params.variants_table" not in runs.columns:
        return []
    runs["experiment_name"] = runs["experiment_id"].map(exp_map)
    rows = []
    for _, r in runs.iterrows():
        variants_table = str(r.get("params.variants_table", "") or "")
        if not variants_table:
            continue
        rows.append(
            {
                "run_id": str(r.get("run_id", "")),
                "run_name": str(r.get("tags.mlflow.runName", "") or ""),
                "experiment_name": str(r.get("experiment_name", "") or ""),
                "variants_table": variants_table,
                "start_time_ms": _start_time_ms(r.get("start_time")),
            }
        )
    return rows


def pull_annotation_results(run_id: str, run_name: str = "") -> pd.DataFrame:
    """Pathogenic variant rows for the View dialog. Each variant_annotation
    run has its own table named via the `pathogenic_table` MLflow tag/param;
    fall back to reconstructing the name if older runs lack the tag."""
    import re
    catalog = os.environ["CORE_CATALOG_NAME"]
    schema = os.environ["CORE_SCHEMA_NAME"]

    run = mlflow.get_run(run_id)
    if not run_name:
        run_name = run.data.tags.get("run_name", "")
    table = run.data.tags.get("pathogenic_table") or run.data.params.get("pathogenic_table")
    if not table:
        safe = re.sub(r"[^a-z0-9_]", "_", (run_name or "").lower())
        safe = re.sub(r"_+", "_", safe).strip("_")[:40] or "unnamed"
        suffix = f"{safe}_{(run_id or 'norun')[:8]}"
        table = f"{catalog}.{schema}.variant_annotation_pathogenic__{suffix}"

    try:
        cols_df = execute_select_query(f"DESCRIBE {table}")
        available_cols = cols_df["col_name"].tolist() if "col_name" in cols_df.columns else []
    except Exception:
        available_cols = []

    extra_cols = "category, condition, " if "category" in available_cols else ""
    query = (
        f"SELECT gene, {extra_cols}chromosome, start as position, ref, alt, zygosity, "
        f"array_join(clinical_significance, ', ') as clinical_significance, "
        f"array_join(disease_name, ', ') as disease_name "
        f"FROM {table} ORDER BY gene, position"
    )
    return execute_select_query(query)


# ─── Variant Scoring (CodonFM-CDWT) ────────────────────────────────────────


def start_variant_scoring(
    user_info: UserInfo,
    input_table: str,
    output_table: str,
    mlflow_experiment_name: str,
    mlflow_run_name: str,
) -> int:
    """Dispatch the CodonFM variant-scoring job. `input_table` may be blank —
    the orchestrator then scores its built-in demo set (BRAF/EGFR)."""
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
        if output_table:
            mlflow.log_param("output_table", output_table)
        job_run_id = execute_workflow(
            job_id=get_job_id("run_variant_scoring_job_id"),
            params={
                "input_table": input_table,
                "output_table": output_table,
                "run_id": mlflow_run_id,
                "user_email": user_info.user_email,
            },
        )
        mlflow.set_tag("origin", "genesis_workbench")
        mlflow.set_tag("feature", "variant_scoring")
        mlflow.set_tag("run_name", mlflow_run_name)
        mlflow.set_tag("created_by", user_info.user_email)
        mlflow.set_tag("job_run_id", job_run_id)
        mlflow.set_tag("job_status", "started")
    return int(job_run_id)


def search_variant_scoring(user_email: str, by: str, text: str) -> list[DBRun]:
    return _search("variant_scoring", user_email, by, text, "params.input_table")


def pull_variant_scoring_results(run_id: str) -> pd.DataFrame:
    """Scored variants for the View dialog, ranked by CodonFM LLR (desc). The
    orchestrator records the destination table in the `output_table` tag;
    fall back to the default results table for older runs. Numeric columns are
    CAST from the string-typed Delta table; error rows sort last (NULL LLR)."""
    catalog = os.environ["CORE_CATALOG_NAME"]
    schema = os.environ["CORE_SCHEMA_NAME"]
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_tracking_uri("databricks")
    run = mlflow.get_run(run_id)
    table = run.data.tags.get("output_table") or run.data.params.get("output_table")
    if not table:
        table = f"{catalog}.{schema}.variant_scoring_results"

    # DESCRIBE-tolerant: a run where NO variant resolved to a codon writes a table with
    # only {id,chrom,pos,ref,alt,error} — the scored columns (gene/codon/llr) are absent.
    # Synthesize those as NULL so /results returns rows instead of 500-ing on a missing column.
    try:
        cols_df = execute_select_query(f"DESCRIBE {table}")
        present = set(cols_df["col_name"].tolist()) if "col_name" in cols_df.columns else set()
    except Exception:
        present = set()

    def _has(c: str) -> bool:
        return (not present) or (c in present)

    # String-typed Delta; map non-numeric sentinels ('nan'/'none'/'') to NULL before casting
    # so unresolved/error rows sort LAST (a bare CAST('nan' AS DOUBLE) is NaN = greatest).
    def _num(c: str) -> str:
        return (
            f"CASE WHEN lower({c}) IN ('nan','none','') THEN NULL ELSE CAST({c} AS DOUBLE) END AS {c}"
            if _has(c) else f"CAST(NULL AS DOUBLE) AS {c}"
        )

    def _str(c: str) -> str:
        return c if _has(c) else f"CAST(NULL AS STRING) AS {c}"

    selects = [
        _str("id"), _str("gene"), _str("transcript"), _str("strand"),
        _str("ref_codon"), _str("alt_codon"),
        _num("codonfm_llr"), _num("ref_ll"), _num("alt_ll"),
    ]
    order = "ORDER BY codonfm_llr DESC NULLS LAST" if _has("codonfm_llr") else ""
    query = f"SELECT {', '.join(selects)} FROM {table} {order}".strip()
    return execute_select_query(query)


# ─── Run details (for View dialogs) ────────────────────────────────────────


def get_run_details(run_id: str) -> dict[str, Any]:
    """MLflow params + tags for any disease-biology run. Used by the View
    dialogs to show input paths + status."""
    # Same set-then-construct dance the other DB helpers do — MlflowClient()
    # silently uses whatever tracking URI is active in the process; without
    # explicitly steering to databricks-uc it sometimes ends up pointing at
    # the local file:// store and `get_run` 404s.
    mlflow.set_registry_uri("databricks-uc")
    mlflow.set_tracking_uri("databricks")
    client = MlflowClient()
    run = client.get_run(run_id)
    return {
        "run_name": run.data.tags.get("mlflow.runName", ""),
        "experiment_id": run.info.experiment_id,
        "status": run.info.status,
        "job_status": run.data.tags.get("job_status", ""),
        "job_run_id": run.data.tags.get("job_run_id", ""),
        "params": dict(run.data.params),
        "tags": {k: v for k, v in run.data.tags.items() if not k.startswith("mlflow.")},
    }
