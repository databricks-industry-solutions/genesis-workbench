# Databricks notebook source
# MAGIC %md
# MAGIC # Ensure the GRCh38 FASTA is available (reuse-if-present-else-stage, serverless CPU)
# MAGIC Keeps variant_scoring STANDALONE: if the variant-calling setup already staged the GRCh38 FASTA
# MAGIC (gwas_reference), reuse it — no-op. Otherwise self-stage it into this submodule's own reference
# MAGIC Volume (download the analysis-set FASTA + `.fai` from the 1000G AWS S3 mirror). Idempotent.

# COMMAND ----------
dbutils.widgets.text("catalog", "genesis_workbench", "Catalog")
dbutils.widgets.text("schema", "genesis_schema", "Schema")
dbutils.widgets.text("fasta_volume", "gwas_reference", "FASTA Volume to reuse if present")
dbutils.widgets.text("ref_volume", "variant_scoring_reference", "This submodule's reference Volume (self-stage)")
dbutils.widgets.text("fasta_rel_path", "genomes/GRCh38_full_analysis_set_plus_decoy_hla.fa", "FASTA rel path")
dbutils.widgets.text("fasta_download_base_url",
    "https://1000genomes.s3.amazonaws.com/technical/reference/GRCh38_reference_genome", "FASTA download base url")

CAT = dbutils.widgets.get("catalog"); SCH = dbutils.widgets.get("schema")
FASTA_VOL = dbutils.widgets.get("fasta_volume"); REF_VOL = dbutils.widgets.get("ref_volume")
REL = dbutils.widgets.get("fasta_rel_path").strip()
BASE = dbutils.widgets.get("fasta_download_base_url").strip().rstrip("/")

# COMMAND ----------
import os, subprocess, urllib.request

reuse = f"/Volumes/{CAT}/{SCH}/{FASTA_VOL}/{REL}"
if os.path.exists(reuse):
    print(f"Reusing existing FASTA at {reuse} (variant-calling setup already staged it).")
    dbutils.notebook.exit("reuse_gwas")

# self-stage into this submodule's own reference Volume
own = f"/Volumes/{CAT}/{SCH}/{REF_VOL}/{REL}"
if os.path.exists(own):
    print(f"FASTA already self-staged at {own}.")
    dbutils.notebook.exit("already_self_staged")

spark.sql(f"CREATE VOLUME IF NOT EXISTS {CAT}.{SCH}.{REF_VOL}")
os.makedirs(os.path.dirname(own), exist_ok=True)
fname = os.path.basename(REL)
local_dir = "/tmp/fasta_dl"; os.makedirs(local_dir, exist_ok=True)

# COMMAND ----------
import shutil
for p in ("/tmp", local_dir):
    try:
        du = shutil.disk_usage(p); print(f"disk {p}: free={du.free/1e9:.1f}GB / total={du.total/1e9:.1f}GB")
    except Exception as e:  # noqa: BLE001
        print(f"disk {p}: n/a ({e})")

# Download the analysis-set FASTA + its .fai from the 1000G S3 mirror to local disk, then sequential-copy.
for suffix in ("", ".fai"):
    url = f"{BASE}/{fname}{suffix}"
    dst_local = os.path.join(local_dir, fname + suffix)
    print("downloading", url)
    urllib.request.urlretrieve(url, dst_local)
    print("  ->", os.path.getsize(dst_local) / 1e9, "GB")

for suffix in ("", ".fai"):
    subprocess.run(["cp", os.path.join(local_dir, fname + suffix), own + suffix], check=True)
print("Self-staged FASTA to", own, "(+ .fai)")
