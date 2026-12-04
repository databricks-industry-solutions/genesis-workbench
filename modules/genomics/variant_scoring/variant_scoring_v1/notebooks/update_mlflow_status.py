# Databricks notebook source
# MAGIC %md
# MAGIC # Update the MLflow run's job_status tag (status task)
# MAGIC Sets `job_status` on a pre-created MLflow run so Search Past Runs reflects the pipeline stage.

# COMMAND ----------
# MAGIC %pip install -q mlflow==2.22.0

# COMMAND ----------
dbutils.widgets.text("mlflow_run_id", "", "MLflow run id")
dbutils.widgets.text("job_status", "complete", "job_status tag value")

run_id = dbutils.widgets.get("mlflow_run_id").strip()
status = dbutils.widgets.get("job_status").strip()

# COMMAND ----------
if run_id:
    import mlflow
    mlflow.set_tracking_uri("databricks")
    from mlflow.tracking import MlflowClient
    MlflowClient().set_tag(run_id, "job_status", status)
    print(f"set job_status={status} on run {run_id}")
else:
    print("no mlflow_run_id provided — skipping")
