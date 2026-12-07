# Databricks notebook source
# MAGIC %md
# MAGIC # Register the CodonFM variant-scoring job with Genesis Workbench
# MAGIC Persists the `run_variant_scoring_job_id` settings row, grants the app service principals run
# MAGIC permission on the job + READ on the Volumes it reads (codonfm weights, the GENCODE reference, and
# MAGIC the gwas_reference FASTA), and registers the `variant_scoring` batch model. No serving endpoint.

# COMMAND ----------

dbutils.widgets.text("catalog", "genesis_workbench", "Catalog")
dbutils.widgets.text("schema", "dev_core", "Schema")
dbutils.widgets.text("codonfm_model_volume", "codonfm_weights", "Shared CodonFM weights Volume")
dbutils.widgets.text("ref_volume", "variant_scoring_reference", "Reference Volume")
dbutils.widgets.text("fasta_volume", "gwas_reference", "FASTA Volume")
dbutils.widgets.text("run_variant_scoring_job_id", "0", "Variant Scoring Job ID")
dbutils.widgets.text("user_email", "a@b.com", "Email of the user running the deploy")
dbutils.widgets.text("sql_warehouse_id", "0", "SQL Warehouse Id")
dbutils.widgets.text("databricks_app_names", "genesis-workbench:mcp-genesis-workbench", "Databricks App Names")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")

# COMMAND ----------

# MAGIC %pip install databricks-sdk==0.50.0 databricks-sql-connector==4.0.3 mlflow==2.22.0

# COMMAND ----------

gwb_library_path = None
for lib in dbutils.fs.ls(f"/Volumes/{catalog}/{schema}/libraries"):
    if lib.name.startswith("genesis_workbench"):
        gwb_library_path = lib.path.replace("dbfs:", "")
print(gwb_library_path)

# COMMAND ----------

# MAGIC %pip install {gwb_library_path} --force-reinstall
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
codonfm_model_volume = dbutils.widgets.get("codonfm_model_volume")
ref_volume = dbutils.widgets.get("ref_volume")
fasta_volume = dbutils.widgets.get("fasta_volume")
run_variant_scoring_job_id = dbutils.widgets.get("run_variant_scoring_job_id")
user_email = dbutils.widgets.get("user_email")
sql_warehouse_id = dbutils.widgets.get("sql_warehouse_id")

# COMMAND ----------

from genesis_workbench.workbench import initialize
databricks_token = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().getOrElse(None)
initialize(core_catalog_name=catalog, core_schema_name=schema, sql_warehouse_id=sql_warehouse_id, token=databricks_token)

# COMMAND ----------

spark.sql(f"USE CATALOG {catalog}")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {schema}")
spark.sql(f"USE SCHEMA {schema}")

# COMMAND ----------

spark.sql(f"""
MERGE INTO settings AS target
USING (SELECT 'run_variant_scoring_job_id' AS key, '{run_variant_scoring_job_id}' AS value, 'genomics' AS module) AS source
ON target.key = source.key AND target.module = source.module
WHEN MATCHED THEN UPDATE SET target.value = source.value
WHEN NOT MATCHED THEN INSERT (key, value, module) VALUES (source.key, source.value, source.module)
""")

# COMMAND ----------

import os
from genesis_workbench.workbench import set_app_permissions_for_job, set_app_permissions_for_volume

_app_names_raw = dbutils.widgets.get("databricks_app_names")
os.environ["DATABRICKS_APP_NAMES"] = ",".join(
    [n.strip() for n in _app_names_raw.replace(":", ",").split(",") if n.strip()]
)

set_app_permissions_for_job(job_id=run_variant_scoring_job_id, user_email=user_email)
# Grant READ on the Volumes the app may read. fasta_volume (gwas_reference) is optional — it only exists
# if the variant-calling setup ran; skip gracefully when variant_scoring is deployed standalone.
for vol in (codonfm_model_volume, ref_volume, fasta_volume):
    try:
        set_app_permissions_for_volume(volume_full_name=f"{catalog}.{schema}.{vol}", write=False)
    except Exception as e:  # noqa: BLE001
        print(f"skip volume grant for {vol} (not present / not grantable): {e}")

# COMMAND ----------

from genesis_workbench.models import register_batch_model

register_batch_model(
    model_name="variant_scoring",
    model_display_name="CodonFM Variant Scoring",
    model_description="Score coding variants by CodonFM (Encodon-5B-CDWT) masked ref/alt codon log-likelihood ratio. Resolves genomic variants to CDS codons via the GENCODE transcript table + the GRCh38 reference; higher LLR = more disruptive. Complements ClinVar annotation (flags novel/VUS/synonymous).",
    model_category="genomics",
    module="genomics",
    job_id=run_variant_scoring_job_id,
    job_name="run_variant_scoring",
    cluster_type="GPU",
    added_by=user_email,
)
