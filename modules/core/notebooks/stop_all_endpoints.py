# Databricks notebook source
# MAGIC %md
# MAGIC ### Stop All Endpoints
# MAGIC Stops every deployed model serving endpoint via the serving `config:stop` API, freeing
# MAGIC their compute (including always-on GPU endpoints that never scale to zero). This is the
# MAGIC reversible inverse of **Start All Endpoints** — a stopped endpoint is not deleted and is
# MAGIC brought back by running Start All Endpoints again.
# MAGIC
# MAGIC The Genesis Workbench app triggers this job from **Settings → Endpoint Management → Stop All
# MAGIC Endpoints**. The app cancels any running keep-alive (Start All Endpoints) run *before*
# MAGIC triggering this job, so pings don't immediately re-wake the endpoints we stop here.
# MAGIC
# MAGIC Stopping is a manage-level operation on each endpoint, which is why it runs inside this job
# MAGIC (executed as the job owner, who holds manage) rather than directly from the app service
# MAGIC principal (which only holds `CAN_QUERY`).

# COMMAND ----------

dbutils.widgets.text("catalog", "genesis_workbench", "Catalog")
dbutils.widgets.text("schema", "genesis_schema", "Schema")
dbutils.widgets.text("sql_warehouse_id", "w123", "SQL Warehouse Id")

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
sql_warehouse_id = dbutils.widgets.get("sql_warehouse_id")

# COMMAND ----------

# MAGIC %pip install databricks-sdk==0.50.0 databricks-sql-connector==4.0.3 mlflow==2.22.0

# COMMAND ----------

# MAGIC %md
# MAGIC #### Install the Genesis Workbench library from the catalog Volume

# COMMAND ----------

gwb_library_path = None
libraries = dbutils.fs.ls(f"/Volumes/{catalog}/{schema}/libraries")
for lib in libraries:
    if(lib.name.startswith("genesis_workbench")):
        gwb_library_path = lib.path.replace("dbfs:","")

print(gwb_library_path)

# COMMAND ----------

# MAGIC %pip install {gwb_library_path} --force-reinstall
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

catalog = dbutils.widgets.get("catalog")
schema = dbutils.widgets.get("schema")
sql_warehouse_id = dbutils.widgets.get("sql_warehouse_id")

from genesis_workbench.workbench import initialize
databricks_token = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().getOrElse(None)
initialize(core_catalog_name=catalog, core_schema_name=schema, sql_warehouse_id=sql_warehouse_id, token=databricks_token)

# COMMAND ----------

# MAGIC %md
# MAGIC #### Stop helper
# MAGIC `config:stop` initiates a stop on a serving endpoint. An endpoint that is already stopped
# MAGIC returns a 400 ("...because it is not started") — that is a success for our purposes, so we
# MAGIC treat it as already-stopped. Transient throttling / server errors are retried so a stop is
# MAGIC not silently lost.

# COMMAND ----------

import requests
import time
from concurrent.futures import ThreadPoolExecutor

db_host = spark.conf.get("spark.databricks.workspaceUrl")
db_token = dbutils.notebook.entry_point.getDbutils().notebook().getContext().apiToken().getOrElse(None)


def stop_endpoint(databricks_instance, endpoint_name, token, max_attempts=3):
    url = f"https://{databricks_instance}/api/2.0/serving-endpoints/{endpoint_name}/config:stop"
    headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
    for attempt in range(1, max_attempts + 1):
        response = requests.post(url, headers=headers)
        if response.status_code == 200:
            print(f"Successfully stopped endpoint: {endpoint_name}")
            return
        # Already-stopped endpoints return 400 with "...because it is not started."
        # (no "already" in the text), so match that phrasing too and log cleanly.
        if response.status_code == 400 and (
            "already" in response.text.lower() or "not started" in response.text.lower()
        ):
            print(f"Endpoint {endpoint_name} is already stopped")
            return
        # Retry transient throttling / server errors so a stop isn't silently lost.
        if response.status_code in (429, 500, 502, 503, 504) and attempt < max_attempts:
            wait = 5 * attempt
            print(f"  stop {endpoint_name} got {response.status_code} (attempt {attempt}/{max_attempts}); retrying in {wait}s")
            time.sleep(wait)
            continue
        print(f"Failed to stop endpoint: {endpoint_name}, Status Code: {response.status_code}, Response: {response.text[:200]}")
        return


def stop_endpoints_parallel(databricks_instance, endpoint_names, token):
    # One worker per endpoint (capped) so ALL endpoints are stopped at once —
    # mirrors the Start All Endpoints sizing (the serverless default pool is tiny).
    max_workers = min(max(len(endpoint_names), 1), 64)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(stop_endpoint, databricks_instance, ep_name, token)
            for ep_name in endpoint_names
        ]
        for future in futures:
            future.result()

# COMMAND ----------

# MAGIC %md
# MAGIC #### Load active endpoints and stop each one

# COMMAND ----------

from genesis_workbench.workbench import execute_select_query
import os

core_catalog = os.environ["CORE_CATALOG_NAME"]
core_schema = os.environ["CORE_SCHEMA_NAME"]

query = f"""
    SELECT model_endpoint_name
    FROM {core_catalog}.{core_schema}.model_deployments
    WHERE is_active = true
"""
endpoints_df = execute_select_query(query)

all_endpoint_names = []
for _, row in endpoints_df.iterrows():
    ep_name = row["model_endpoint_name"]
    if ep_name and ep_name not in all_endpoint_names:
        all_endpoint_names.append(ep_name)

print(f"Total active endpoints to stop: {len(all_endpoint_names)}")

# COMMAND ----------

if len(all_endpoint_names) == 0:
    print("No active endpoints found. Nothing to do.")
    dbutils.notebook.exit("No endpoints to stop")

print(f"Stopping all {len(all_endpoint_names)} endpoints...")
stop_endpoints_parallel(db_host, all_endpoint_names, db_token)

print("\nStop requests sent for all active endpoints.")
dbutils.notebook.exit(f"Stopped {len(all_endpoint_names)} endpoints")
