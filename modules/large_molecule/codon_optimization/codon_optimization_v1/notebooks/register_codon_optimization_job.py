# Databricks notebook source
# MAGIC %md
# MAGIC # Register the CodonFM codon-optimization job with Genesis Workbench
# MAGIC Persists the `run_codon_optimization_job_id` settings row, grants the app service principals run
# MAGIC permission on the job + READ on the codonfm weights Volume, and registers the `codon_optimization`
# MAGIC batch model. No serving endpoint; no staging (weights staged by the codonfm submodule).

# COMMAND ----------

dbutils.widgets.text("catalog", "genesis_workbench", "Catalog")
dbutils.widgets.text("schema", "dev_core", "Schema")
dbutils.widgets.text("codonfm_model_volume", "codonfm_weights", "Shared CodonFM weights Volume")
dbutils.widgets.text("run_codon_optimization_job_id", "0", "Codon Optimization Job ID")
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
run_codon_optimization_job_id = dbutils.widgets.get("run_codon_optimization_job_id")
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
USING (SELECT 'run_codon_optimization_job_id' AS key, '{run_codon_optimization_job_id}' AS value, 'large_molecule' AS module) AS source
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

set_app_permissions_for_job(job_id=run_codon_optimization_job_id, user_email=user_email)
set_app_permissions_for_volume(volume_full_name=f"{catalog}.{schema}.{codonfm_model_volume}", write=False)

# COMMAND ----------

from genesis_workbench.models import register_batch_model

register_batch_model(
    model_name="codon_optimization",
    model_display_name="CodonFM Codon Optimization",
    model_description="Turn a designed protein into an expression-optimized, orderable coding sequence via CodonFM (base Encodon-5B) masked synonymous-decode optimization. Reports the pseudo-log-likelihood expressibility gain + GC%, protein held fixed. The design->make-able bridge for antibody/enzyme/binder designs.",
    model_category="large_molecule",
    module="large_molecule",
    job_id=run_codon_optimization_job_id,
    job_name="run_codon_optimization",
    cluster_type="GPU",
    added_by=user_email,
)
