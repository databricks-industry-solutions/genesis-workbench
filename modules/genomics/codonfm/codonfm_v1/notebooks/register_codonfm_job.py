# Databricks notebook source
# MAGIC %md
# MAGIC # Register the CodonFM batch model with Genesis Workbench
# MAGIC Writes the `run_codonfm_job_id` settings row, grants the app service principals run permission on
# MAGIC the job + READ on the model Volume (so workflows can restore the weights), and registers the
# MAGIC `codonfm` batch model. Mirrors the OpenFold3 register job. **No serving endpoint** — all genomics
# MAGIC is batch; CodonFM is loaded in-job from the Volume-staged weights.

# COMMAND ----------

dbutils.widgets.text("catalog", "genesis_workbench", "Catalog")
dbutils.widgets.text("schema", "dev_core", "Schema")
dbutils.widgets.text("model_volume", "codonfm_weights", "Shared CodonFM weights Volume")
dbutils.widgets.text("run_codonfm_job_id", "0", "CodonFM Run Job ID")
dbutils.widgets.text("user_email", "a@b.com", "Email of the user running the deploy")
dbutils.widgets.text("sql_warehouse_id", "0", "SQL Warehouse Id")
dbutils.widgets.text("databricks_app_names", "genesis-workbench:mcp-genesis-workbench", "Databricks App Names (colon/comma-separated, UI + MCP)")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")

# COMMAND ----------

# MAGIC %pip install databricks-sdk==0.50.0 databricks-sql-connector==4.0.3 mlflow==2.22.0

# COMMAND ----------

gwb_library_path = None
libraries = dbutils.fs.ls(f"/Volumes/{catalog}/{schema}/libraries")
for lib in libraries:
    if lib.name.startswith("genesis_workbench"):
        gwb_library_path = lib.path.replace("dbfs:", "")

print(gwb_library_path)

# COMMAND ----------

# MAGIC %pip install {gwb_library_path} --force-reinstall
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
model_volume = dbutils.widgets.get("model_volume")
run_codonfm_job_id = dbutils.widgets.get("run_codonfm_job_id")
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
USING (SELECT 'run_codonfm_job_id' AS key, '{run_codonfm_job_id}' AS value, 'genomics' AS module) AS source
ON target.key = source.key AND target.module = source.module
WHEN MATCHED THEN UPDATE SET target.value = source.value
WHEN NOT MATCHED THEN INSERT (key, value, module) VALUES (source.key, source.value, source.module)
""")

# COMMAND ----------

# Grant the app service principals run permission on the batch job + READ on the model Volume (so batch
# workflows can restore the Encodon-5B weights).
import os
from genesis_workbench.workbench import (
    set_app_permissions_for_job,
    set_app_permissions_for_volume,
)

_app_names_raw = dbutils.widgets.get("databricks_app_names")
os.environ["DATABRICKS_APP_NAMES"] = ",".join(
    [n.strip() for n in _app_names_raw.replace(":", ",").split(",") if n.strip()]
)

set_app_permissions_for_job(job_id=run_codonfm_job_id, user_email=user_email)
set_app_permissions_for_volume(
    volume_full_name=f"{catalog}.{schema}.{model_volume}",
    write=False,
)

# COMMAND ----------

from genesis_workbench.models import register_batch_model

register_batch_model(
    model_name="codonfm",
    model_display_name="CodonFM Encodon-5B",
    model_description="NVIDIA CodonFM (Encodon-5B) codon language model for batch workflows: synonymous-variant impact scoring (ref/alt log-likelihood ratio) and codon optimization. Weights staged to the model Volume; no serving endpoint.",
    model_category="genomics",
    module="genomics",
    job_id=run_codonfm_job_id,
    job_name="run_codonfm",
    cluster_type="GPU",
    added_by=user_email,
)
