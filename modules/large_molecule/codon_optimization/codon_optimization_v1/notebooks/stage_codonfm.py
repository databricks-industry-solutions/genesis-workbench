# Databricks notebook source
# MAGIC %md
# MAGIC # Stage the base CodonFM Encodon-5B weights (stage-if-absent, serverless CPU)
# MAGIC Keeps codon_optimization STANDALONE: ensures the base 5B is present in the shared CodonFM weights
# MAGIC Volume (`weights/` subdir), creating the Volume if needed and downloading only if absent. If the
# MAGIC codonfm submodule (or another module) already staged it, this is a no-op. Download-to-local then
# MAGIC sequential-copy to the Volume (FUSE-safe). Idempotent via a `.codonfm_complete` marker.

# COMMAND ----------
# MAGIC %pip install -q "huggingface_hub"

# COMMAND ----------
dbutils.widgets.text("catalog", "genesis_workbench", "Catalog")
dbutils.widgets.text("schema", "genesis_schema", "Schema")
dbutils.widgets.text("codonfm_model_volume", "codonfm_weights", "Shared CodonFM weights Volume")
dbutils.widgets.text("hf_repo", "nvidia/CodonFM-Encodon-5B-v1", "HF repo (base 5B)")
dbutils.widgets.text("weights_file", "CodonFM-Encodon-5B-v1.safetensors", "Weights file")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
VOLUME = dbutils.widgets.get("codonfm_model_volume")
HF_REPO = dbutils.widgets.get("hf_repo").strip()
WEIGHTS_FILE = dbutils.widgets.get("weights_file").strip()

# COMMAND ----------
import os, shutil, subprocess, time

LOCAL = "/tmp/codonfm_dl"
VOL = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/weights"
MARKER = os.path.join(VOL, ".codonfm_complete")
# Shared weights Volume is not bundle-owned — ensure it exists so this module can deploy standalone.
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.{VOLUME}")
os.makedirs(LOCAL, exist_ok=True)
os.makedirs(VOL, exist_ok=True)

if os.path.exists(MARKER):
    print("Base 5B already staged (.codonfm_complete present) — nothing to do.")
    dbutils.notebook.exit("already_staged")

for p in ("/tmp", LOCAL, VOL):
    try:
        du = shutil.disk_usage(p)
        print(f"disk {p}: free={du.free/1e9:.1f}GB / total={du.total/1e9:.1f}GB")
    except Exception as e:  # noqa: BLE001
        print(f"disk {p}: n/a ({e})")

# COMMAND ----------
from huggingface_hub import snapshot_download
t0 = time.time()
d = snapshot_download(repo_id=HF_REPO, local_dir=LOCAL, allow_patterns=[WEIGHTS_FILE, "config.json"])
print(f"downloaded in {time.time()-t0:.1f}s; files: {os.listdir(d)}")

for fn in (WEIGHTS_FILE, "config.json"):
    src, dst = os.path.join(LOCAL, fn), os.path.join(VOL, fn)
    subprocess.run(["cp", src, dst], check=True)
    print(f"copied {fn} -> {dst} ({os.path.getsize(dst)/1e9:.2f} GB)")

with open(MARKER, "w") as f:
    f.write(f"{HF_REPO}\n")
print("Staged base 5B to", VOL, os.listdir(VOL))
