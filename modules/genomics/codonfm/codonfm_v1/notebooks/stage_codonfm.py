# Databricks notebook source
# MAGIC %md
# MAGIC # Stage the CodonFM Encodon-5B weights to the model Volume (deploy-time, serverless CPU)
# MAGIC
# MAGIC Downloads the ~19 GB Encodon-5B weights (`CodonFM-Encodon-5B-v1.safetensors` + `config.json`) ONCE
# MAGIC here and persists them to the model Volume, so every batch run just restores them and never
# MAGIC re-downloads. HF/xet multipart writes are rejected by a UC Volume FUSE mount — so we download to
# MAGIC LOCAL disk first, then **sequential-copy** to the Volume. Runs on serverless CPU (no GPU to
# MAGIC download), and writes a `.codonfm_complete` marker the batch jobs check. Idempotent: no-op if marked.

# COMMAND ----------
# MAGIC %pip install -q "huggingface_hub"

# COMMAND ----------
dbutils.widgets.text("catalog", "genesis_workbench", "Catalog")
dbutils.widgets.text("schema", "genesis_schema", "Schema")
dbutils.widgets.text("model_volume", "codonfm_weights", "Shared CodonFM weights Volume")
dbutils.widgets.text("hf_repo", "nvidia/CodonFM-Encodon-5B-v1", "HF repo")
dbutils.widgets.text("hf_weights_file", "CodonFM-Encodon-5B-v1.safetensors", "Weights file")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
VOLUME = dbutils.widgets.get("model_volume")
HF_REPO = dbutils.widgets.get("hf_repo").strip()
WEIGHTS_FILE = dbutils.widgets.get("hf_weights_file").strip()

# COMMAND ----------
import os, shutil, subprocess

LOCAL = "/tmp/codonfm_dl"
VOL = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/weights"
MARKER = os.path.join(VOL, ".codonfm_complete")
# Shared weights Volume is not bundle-owned — ensure it exists so any module can deploy standalone.
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.{VOLUME}")
os.makedirs(LOCAL, exist_ok=True)
os.makedirs(VOL, exist_ok=True)

if os.path.exists(MARKER):
    print("Weights already staged (.codonfm_complete present) — nothing to do.")
    dbutils.notebook.exit("already_staged")

# Free-space diagnostics — the ~19 GB download lives under /tmp before the sequential copy to the Volume.
for p in ("/tmp", LOCAL, VOL):
    try:
        du = shutil.disk_usage(p)
        print(f"disk {p}: free={du.free/1e9:.1f}GB / total={du.total/1e9:.1f}GB")
    except Exception as e:  # noqa: BLE001
        print(f"disk {p}: n/a ({e})")

# COMMAND ----------
# DBTITLE 1,Download weights to local disk (HF is public / not gated — no token)
from huggingface_hub import snapshot_download
import time

t0 = time.time()
d = snapshot_download(repo_id=HF_REPO, local_dir=LOCAL,
                      allow_patterns=[WEIGHTS_FILE, "config.json"])
print(f"downloaded in {time.time()-t0:.1f}s; files: {os.listdir(d)}")
assert os.path.exists(os.path.join(LOCAL, WEIGHTS_FILE)), "weights file missing after download"
assert os.path.exists(os.path.join(LOCAL, "config.json")), "config.json missing after download"

# COMMAND ----------
# DBTITLE 1,Sequential-copy to the Volume (FUSE-safe), then the completion marker
for fn in (WEIGHTS_FILE, "config.json"):
    src = os.path.join(LOCAL, fn)
    dst = os.path.join(VOL, fn)
    subprocess.run(["cp", src, dst], check=True)
    print(f"copied {fn} -> {dst} ({os.path.getsize(dst)/1e9:.2f} GB)")

with open(MARKER, "w") as f:
    f.write(f"{HF_REPO}\n")
print("Staged weights to", VOL)
print("Contents:", os.listdir(VOL))
