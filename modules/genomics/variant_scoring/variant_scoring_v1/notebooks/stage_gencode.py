# Databricks notebook source
# MAGIC %md
# MAGIC # Build the GENCODE transcript table for codon resolution (deploy-time, serverless CPU)
# MAGIC Downloads a GENCODE GRCh38 GTF and runs NVIDIA's `data_scripts/process_gtf.py` to produce the
# MAGIC protein-coding transcript table (chrom, strand, cdsStart/End, coding-exon coords) the variant-scoring
# MAGIC job uses to map a genomic variant to its CDS codon. Persists to the reference Volume. Idempotent.
# MAGIC Pairs with the GRCh38 FASTA already staged for variant calling (reused, not downloaded).

# COMMAND ----------
# MAGIC %pip install -q polars

# COMMAND ----------
dbutils.widgets.text("catalog", "genesis_workbench", "Catalog")
dbutils.widgets.text("schema", "genesis_schema", "Schema")
dbutils.widgets.text("ref_volume", "variant_scoring_reference", "Reference Volume")
dbutils.widgets.text("gencode_gtf_url",
    "https://ftp.ebi.ac.uk/pub/databases/gencode/Gencode_human/release_47/gencode.v47.basic.annotation.gtf.gz",
    "GENCODE GTF url")
dbutils.widgets.text("codonfm_git_url", "https://github.com/NVIDIA-BioNeMo/CodonFM", "CodonFM source repo")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
REF_VOLUME = dbutils.widgets.get("ref_volume")
GTF_URL = dbutils.widgets.get("gencode_gtf_url").strip()
GIT_URL = dbutils.widgets.get("codonfm_git_url").strip()

# COMMAND ----------
import os, sys, gzip, shutil, subprocess, urllib.request, tarfile

VOL = f"/Volumes/{CATALOG}/{SCHEMA}/{REF_VOLUME}/gencode"
MARKER = os.path.join(VOL, ".gencode_complete")
os.makedirs(VOL, exist_ok=True)
if os.path.exists(MARKER):
    print("GENCODE table already staged (.gencode_complete present) — nothing to do.")
    dbutils.notebook.exit("already_staged")

for p in ("/tmp", VOL):
    try:
        du = shutil.disk_usage(p)
        print(f"disk {p}: free={du.free/1e9:.1f}GB / total={du.total/1e9:.1f}GB")
    except Exception as e:  # noqa: BLE001
        print(f"disk {p}: n/a ({e})")

# COMMAND ----------
# DBTITLE 1,Download GENCODE GTF (gunzip) + clone CodonFM for process_gtf.py
gz = "/tmp/gencode.gtf.gz"
gtf = "/tmp/gencode.gtf"
urllib.request.urlretrieve(GTF_URL, gz)
with gzip.open(gz, "rt") as fin, open(gtf, "w") as fout:
    shutil.copyfileobj(fin, fout)
print("GTF lines:", sum(1 for _ in open(gtf)))

tgz = "/tmp/codonfm.tgz"
urllib.request.urlretrieve(GIT_URL.replace("github.com", "codeload.github.com").rstrip("/")
                           + "/tar.gz/refs/heads/main", tgz)
with tarfile.open(tgz) as t:
    t.extractall("/tmp/codonfm_repo")
root = next(os.path.join("/tmp/codonfm_repo", d) for d in os.listdir("/tmp/codonfm_repo")
            if os.path.isdir(os.path.join("/tmp/codonfm_repo", d)))
sys.path.insert(0, os.path.join(root, "data_scripts"))

# COMMAND ----------
# DBTITLE 1,Run NVIDIA process_gtf.py -> transcript table, copy to the reference Volume
from process_gtf import process_gtf_files
process_gtf_files([gtf], output_dir="/tmp/gtf_out")

produced = [f for f in os.listdir("/tmp/gtf_out") if f.endswith(".processed.tsv")]
assert produced, f"process_gtf produced no .processed.tsv: {os.listdir('/tmp/gtf_out')}"
import pandas as pd
for fn in produced:
    src = os.path.join("/tmp/gtf_out", fn)
    dst = os.path.join(VOL, fn)
    subprocess.run(["cp", src, dst], check=True)
    n = len(pd.read_csv(dst, sep="\t"))
    print(f"staged {fn} -> {dst} ({n} transcripts)")

with open(MARKER, "w") as f:
    f.write(GTF_URL + "\n" + ",".join(produced) + "\n")
print("GENCODE table staged to", VOL, os.listdir(VOL))
