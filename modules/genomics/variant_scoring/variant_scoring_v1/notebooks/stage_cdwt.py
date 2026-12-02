# Databricks notebook source
# MAGIC %md
# MAGIC # Stage the CodonFM Encodon-5B-CDWT weights to the model Volume (deploy-time, serverless CPU)
# MAGIC CDWT (codon-weighted masking) is the checkpoint NVIDIA uses for variant effect prediction. Same
# MAGIC staging shape as the codonfm submodule's stage_codonfm: download to local disk, sequential-copy to
# MAGIC the codonfm Volume's `weights_cdwt/` subdir (FUSE-safe), write a `.cdwt_complete` marker. Idempotent.

# COMMAND ----------
# MAGIC %pip install -q "huggingface_hub"

# COMMAND ----------
dbutils.widgets.text("catalog", "genesis_workbench", "Catalog")
dbutils.widgets.text("schema", "genesis_schema", "Schema")
dbutils.widgets.text("codonfm_model_volume", "codonfm_weights", "Shared CodonFM weights Volume")
dbutils.widgets.text("cdwt_hf_repo", "nvidia/CodonFM-Encodon-5B-CDWT-v1", "HF repo (CDWT)")
dbutils.widgets.text("cdwt_weights_file", "CodonFM-Encodon-5B-CDWT-v1.safetensors", "Weights file")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
VOLUME = dbutils.widgets.get("codonfm_model_volume")
HF_REPO = dbutils.widgets.get("cdwt_hf_repo").strip()
WEIGHTS_FILE = dbutils.widgets.get("cdwt_weights_file").strip()

# COMMAND ----------
import os, shutil, subprocess, time

LOCAL = "/tmp/cdwt_dl"
VOL = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/weights_cdwt"
MARKER = os.path.join(VOL, ".cdwt_complete")
# Shared weights Volume is not bundle-owned — ensure it exists so variant_scoring can deploy standalone.
spark.sql(f"CREATE VOLUME IF NOT EXISTS {CATALOG}.{SCHEMA}.{VOLUME}")
os.makedirs(LOCAL, exist_ok=True)
os.makedirs(VOL, exist_ok=True)

if os.path.exists(MARKER):
    print("CDWT already staged (.cdwt_complete present) — nothing to do.")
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
print("Staged CDWT to", VOL, os.listdir(VOL))
