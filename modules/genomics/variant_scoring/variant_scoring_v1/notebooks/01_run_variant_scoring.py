# Databricks notebook source
# MAGIC %md
# MAGIC # CodonFM variant scoring (orchestrator) — serverless H100
# MAGIC For each coding variant: resolve `(CDS, codon_idx, ref/alt codon)` from the GENCODE transcript table
# MAGIC (NVIDIA `process_gtf.py` output) + the reused GRCh38 FASTA (`pyfaidx`), then score with the CodonFM
# MAGIC **Encodon-5B-CDWT** masked ref/alt log-likelihood ratio (`predict_mutation`). Higher LLR ⇒ the model
# MAGIC finds the alt codon less plausible ⇒ more likely disruptive. Writes a `codonfm_llr` results table.
# MAGIC Gotchas (validated): xformers→SDPA monkeypatch; pad token length to a multiple of 8.

# COMMAND ----------
# MAGIC %pip install -q "lightning==2.6.6" "torchmetrics==1.9.0" "transformers==5.19.0" \
# MAGIC   "safetensors==0.8.0" "einops==0.8.2" "peft==0.21.2" "xformers==0.0.35" "fiddle==0.3.0" \
# MAGIC   "pyfaidx" "mlflow==2.22.0"

# COMMAND ----------
dbutils.library.restartPython()

# COMMAND ----------
dbutils.widgets.text("catalog", "genesis_workbench", "Catalog")
dbutils.widgets.text("schema", "genesis_schema", "Schema")
dbutils.widgets.text("codonfm_model_volume", "codonfm", "CodonFM model Volume")
dbutils.widgets.text("cdwt_weights_file", "CodonFM-Encodon-5B-CDWT-v1.safetensors", "CDWT weights file")
dbutils.widgets.text("ref_volume", "variant_scoring_reference", "Reference Volume (GENCODE table)")
dbutils.widgets.text("fasta_volume", "gwas_reference", "FASTA Volume")
dbutils.widgets.text("fasta_rel_path", "genomes/GRCh38_full_analysis_set_plus_decoy_hla.fa", "FASTA path")
dbutils.widgets.text("codonfm_git_url", "https://github.com/NVIDIA-BioNeMo/CodonFM", "CodonFM source repo")
dbutils.widgets.text("input_table", "", "Input variants table (chrom,pos,ref,alt[,id] OR Glow/VCF schema)")
dbutils.widgets.text("output_table", "", "Output Delta table (default <cat>.<sch>.variant_scoring_results)")
dbutils.widgets.text("max_variants", "5000", "Max coding variants to score (cap for large input tables)")
dbutils.widgets.text("user_email", "a@b.com", "User email")
dbutils.widgets.text("run_id", "run", "MLflow run id (pre-created by dispatcher; empty = create)")

W = {k: dbutils.widgets.get(k) for k in
     ["catalog", "schema", "codonfm_model_volume", "cdwt_weights_file", "ref_volume",
      "fasta_volume", "fasta_rel_path", "codonfm_git_url", "input_table", "output_table",
      "max_variants", "user_email", "run_id"]}
CAT, SCH = W["catalog"], W["schema"]
OUTPUT_TABLE = W["output_table"] or f"{CAT}.{SCH}.variant_scoring_results"

# COMMAND ----------
import os, sys, json, time, glob, traceback, urllib.request, tarfile, subprocess
import mlflow
from mlflow.tracking import MlflowClient
mlflow.set_tracking_uri("databricks")

_run_id = W["run_id"] if W["run_id"] and W["run_id"] != "run" else None
if _run_id:
    _ctx = mlflow.start_run(run_id=_run_id)
else:
    mlflow.set_experiment(f"/Users/{W['user_email']}/variant_scoring")
    _ctx = mlflow.start_run(run_name="variant_scoring")

def set_status(s):
    try:
        MlflowClient().set_tag(mlflow.active_run().info.run_id, "job_status", s)
    except Exception:
        pass

# COMMAND ----------
try:
    with _ctx:
        for k, v in [("origin", "genesis_workbench"), ("feature", "variant_scoring"),
                     ("created_by", W["user_email"]), ("job_status", "started")]:
            mlflow.set_tag(k, v)

        # ---- clone CodonFM source + route attention through torch SDPA ----
        tgz = "/tmp/codonfm.tgz"
        urllib.request.urlretrieve(W["codonfm_git_url"].replace("github.com", "codeload.github.com").rstrip("/")
                                   + "/tar.gz/refs/heads/main", tgz)
        with tarfile.open(tgz) as t:
            t.extractall("/tmp/codonfm_repo")
        root = next(os.path.join("/tmp/codonfm_repo", d) for d in os.listdir("/tmp/codonfm_repo")
                    if os.path.isdir(os.path.join("/tmp/codonfm_repo", d)))
        sys.path.insert(0, root)
        import torch, torch.nn.functional as F
        import xformers.ops as xops
        def _sdpa(query, key, value, attn_bias=None, p=0.0, op=None, scale=None, **kw):
            q, k, v = (x.transpose(1, 2) for x in (query, key, value))
            mask = attn_bias.to(q.dtype) if isinstance(attn_bias, torch.Tensor) else None
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=(p or 0.0), scale=scale)
            return out.transpose(1, 2).contiguous()
        xops.memory_efficient_attention = _sdpa

        # ---- load CodonFM CDWT from the codonfm Volume (weights_cdwt) ----
        set_status("loading_model")
        wdir = f"/Volumes/{CAT}/{SCH}/{W['codonfm_model_volume']}/weights_cdwt"
        local = "/tmp/cdwt"; os.makedirs(local, exist_ok=True)
        for fn in (W["cdwt_weights_file"], "config.json"):
            if not os.path.exists(os.path.join(local, fn)):
                subprocess.run(["cp", os.path.join(wdir, fn), os.path.join(local, fn)], check=True)
        from src.inference.encodon import EncodonInference
        from src.tokenizer import Tokenizer
        from src.data.preprocess.codon_sequence import process_item  # noqa: F401 (parity ref)
        m = EncodonInference(model_path=os.path.join(local, W["cdwt_weights_file"]),
                             task_type="mutation_prediction")
        m.configure_model(); m = m.to("cuda").eval()
        tok = Tokenizer()
        cod2id = {c: tok.encoder[c] for c in tok.codons}

        # ---- reference: GENCODE transcript table (pandas) + GRCh38 FASTA (pyfaidx) ----
        import pandas as pd, numpy as np
        from pyfaidx import Fasta
        tsv = sorted(glob.glob(f"/Volumes/{CAT}/{SCH}/{W['ref_volume']}/gencode/*.processed.tsv"))[0]
        TX = pd.read_csv(tsv, sep="\t")
        # reuse the variant-calling FASTA if present, else this submodule's self-staged copy (stage_fasta)
        _fa_cands = [f"/Volumes/{CAT}/{SCH}/{W['fasta_volume']}/{W['fasta_rel_path']}",
                     f"/Volumes/{CAT}/{SCH}/{W['ref_volume']}/{W['fasta_rel_path']}"]
        FASTA = next((p for p in _fa_cands if os.path.exists(p)), None)
        assert FASTA, f"GRCh38 FASTA not found in {_fa_cands} — run stage_fasta first"
        fa = Fasta(FASTA, build_index=False)
        _COMP = str.maketrans("ACGTN", "TGCAN")
        def _rc(s): return s.translate(_COMP)[::-1]
        MAXC = 2040  # keep CLS+codons+SEP within the 2046-token context

        def resolve(chrom, pos1, ref, alt):
            pos0 = pos1 - 1
            cand = TX[(TX.chrom == chrom) & (TX.cdsStart <= pos0) & (pos0 < TX.cdsEnd)]
            best = None
            for _, r in cand.iterrows():
                starts = [int(x) for x in str(r.exonStarts).strip(",").split(",") if x]
                ends = [int(x) for x in str(r.exonEnds).strip(",").split(",") if x]
                plus = "".join(str(fa[chrom][s:e]) for s, e in zip(starts, ends))
                L = len(plus)
                g, found = 0, False
                for s, e in zip(starts, ends):
                    if s <= pos0 < e:
                        g += pos0 - s; found = True; break
                    g += e - s
                if not found:
                    continue
                strand = r.strand
                cds = plus if strand == "+" else _rc(plus)
                off = g if strand == "+" else (L - 1 - g)
                ref_tx = ref if strand == "+" else _rc(ref)
                alt_tx = alt if strand == "+" else _rc(alt)
                ci = off // 3; j = off % 3
                ref_codon = cds[ci * 3:ci * 3 + 3]
                alt_codon = ref_codon[:j] + alt_tx + ref_codon[j + 1:]
                rec = {"transcript": r["name"], "gene": r.get("gene_name"), "strand": strand,
                       "cds": cds.upper(), "codon_idx": ci, "ref_codon": ref_codon.upper(),
                       "alt_codon": alt_codon.upper(), "ref_matches": cds[off].upper() == ref_tx.upper(),
                       "cds_len_codons": L // 3}
                if best is None or rec["cds_len_codons"] > best["cds_len_codons"]:
                    best = rec
            return best

        def score(rec):
            """Masked ref/alt LLR via predict_mutation (windows long CDS around the codon)."""
            codons = [rec["cds"][i:i + 3] for i in range(0, len(rec["cds"]) - len(rec["cds"]) % 3, 3)]
            ci = rec["codon_idx"]
            if len(codons) > MAXC:                        # window around the mutation
                lo = max(0, min(ci - MAXC // 2, len(codons) - MAXC)); codons = codons[lo:lo + MAXC]; ci -= lo
            if not all(c in cod2id for c in codons):
                return None                               # N / non-ACGT codon
            pad8 = lambda L: ((L + 7) // 8) * 8
            real = len(codons) + 2; Lp = pad8(real)
            ids = [tok.cls_token_id] + [cod2id[c] for c in codons] + [tok.sep_token_id] + [tok.pad_token_id] * (Lp - real)
            ids[ci + 1] = tok.mask_token_id
            attn = [1] * real + [0] * (Lp - real)
            batch = {"input_ids": torch.tensor(ids).unsqueeze(0).to("cuda"),
                     "attention_mask": torch.tensor(attn).unsqueeze(0).to("cuda"),
                     "mutation_token_idx": torch.tensor([ci + 1]).to("cuda"),
                     "ref_codon_toks": torch.tensor([cod2id[rec["ref_codon"]]]).to("cuda"),
                     "alt_codon_toks": torch.tensor([cod2id[rec["alt_codon"]]]).to("cuda")}
            out = m.predict_mutation(batch)
            return (float(out.ref_likelihoods[0]), float(out.alt_likelihoods[0]), float(out.likelihood_ratios[0]))

        # ---- input variants: table (schema-normalized + coding prefilter + cap), else demo ----
        # Accepts native (chrom,pos,ref,alt[,id]) AND the Glow/VCF-ingestion schema
        # (contigName, start [0-based], referenceAllele, alternateAlleles[], names[]). Upstream
        # tables (VCF ingestion / variant annotation) are whole-exome (~1M variants, mostly
        # non-coding), so we restrict to GENCODE chroms + variants inside a CDS span IN SPARK /
        # numpy before the per-variant GPU loop, and cap the count — scoring only applies to
        # coding variants anyway.
        if W["input_table"]:
            import numpy as np
            # NB: alias pyspark functions as SF, NOT F — the CodonFM attention monkeypatch above
            # binds `F = torch.nn.functional` at this scope and calls F.scaled_dot_product_attention;
            # importing pyspark.sql.functions as F here would shadow it and break every score().
            import pyspark.sql.functions as SF
            from pyspark.sql.types import ArrayType

            sdf = spark.table(W["input_table"])
            cmap = {c.lower(): c for c in sdf.columns}
            def _col(*names):
                for nm in names:
                    if nm.lower() in cmap:
                        return cmap[nm.lower()]
                return None
            c_chrom = _col("chrom", "contigName", "chromosome", "chr")
            c_pos = _col("pos", "position")
            c_start = _col("start")                       # Glow/VCF 0-based
            c_ref = _col("ref", "referenceAllele")
            c_alt = _col("alt", "alternateAlleles")
            c_id = _col("id", "name", "names")
            if not (c_chrom and c_ref and c_alt and (c_pos or c_start)):
                raise ValueError(
                    "input table needs chrom/pos/ref/alt (or Glow contigName/start/"
                    f"referenceAllele/alternateAlleles). Columns seen: {list(sdf.columns)}")

            def _scalar(col_name):
                e = SF.col(col_name)
                return SF.element_at(e, 1) if isinstance(sdf.schema[col_name].dataType, ArrayType) else e

            chrom_e = SF.col(c_chrom).cast("string")
            chrom_e = SF.when(chrom_e.startswith("chr"), chrom_e).otherwise(SF.concat(SF.lit("chr"), chrom_e))
            pos_e = SF.col(c_pos).cast("long") if c_pos else (SF.col(c_start).cast("long") + SF.lit(1))
            ref_e = _scalar(c_ref).cast("string")
            alt_e = _scalar(c_alt).cast("string")
            # Fall back to chrom:pos when the id column is absent OR null (e.g. Glow `names` is
            # often null), so result rows always have a usable, unique-ish label.
            _fallback_id = SF.concat_ws(":", chrom_e, pos_e.cast("string"))
            id_e = SF.coalesce(_scalar(c_id).cast("string"), _fallback_id) if c_id else _fallback_id

            gencode_chroms = sorted(set(TX["chrom"].astype(str)))
            norm = (sdf.select(chrom_e.alias("chrom"), pos_e.alias("pos"), ref_e.alias("ref"),
                               alt_e.alias("alt"), id_e.alias("id"))
                       .where(SF.col("chrom").isin(gencode_chroms))
                       .where(SF.col("pos").isNotNull() & SF.col("ref").isNotNull() & SF.col("alt").isNotNull()))
            vdf = norm.toPandas()
            n_in = len(vdf)

            # Build merged coding-EXON intervals per chrom (each exon ∩ [cdsStart,cdsEnd]),
            # then a vectorized membership test keeps only variants in actual coding sequence.
            # Using exons (not the whole CDS span) matters: the span includes introns, so a
            # span filter fills the cap with intronic variants that resolve to no codon.
            from collections import defaultdict
            _ivs = defaultdict(list)
            _cds = TX[TX["cdsStart"] < TX["cdsEnd"]]
            for _, r in _cds.iterrows():
                cs, ce = int(r["cdsStart"]), int(r["cdsEnd"])
                es = [int(x) for x in str(r["exonStarts"]).strip(",").split(",") if x != ""]
                ee = [int(x) for x in str(r["exonEnds"]).strip(",").split(",") if x != ""]
                for s, e in zip(es, ee):
                    a, b = max(s, cs), min(e, ce)       # coding portion of this exon
                    if a < b:
                        _ivs[str(r["chrom"])].append((a, b))
            merged = {}
            for ch, lst in _ivs.items():
                lst.sort()
                ms, me = [], []
                cs, ce = lst[0]
                for a, b in lst[1:]:
                    if a <= ce:
                        ce = max(ce, b)
                    else:
                        ms.append(cs); me.append(ce); cs, ce = a, b
                ms.append(cs); me.append(ce)
                merged[ch] = (np.array(ms), np.array(me))

            mask = np.zeros(n_in, dtype=bool)
            if n_in:
                pos0 = vdf["pos"].to_numpy(dtype=np.int64) - 1
                chroms = vdf["chrom"].to_numpy().astype(str)
                for ch in np.unique(chroms):
                    if ch not in merged:
                        continue
                    ms, me = merged[ch]
                    sel = np.where(chroms == ch)[0]
                    p = pos0[sel]
                    idx = np.searchsorted(ms, p, side="right") - 1
                    ok = (idx >= 0) & (p < me[np.clip(idx, 0, len(me) - 1)])
                    mask[sel] = ok
            vdf = vdf[mask].sort_values(["chrom", "pos"]).reset_index(drop=True)
            n_coding = len(vdf)

            try:
                CAP = max(1, int(W["max_variants"]))
            except (TypeError, ValueError):
                CAP = 5000
            truncated = n_coding > CAP
            if truncated:
                vdf = vdf.head(CAP)
            print(f"[scale] {n_in} variants on GENCODE chroms → {n_coding} in coding spans → "
                  f"scoring {len(vdf)}" + (f" (capped at {CAP}; narrow the input for full coverage)" if truncated else ""))
            mlflow.set_tag("input_variants", str(n_in))
            mlflow.set_tag("coding_variants", str(n_coding))
            mlflow.set_tag("scored_capped", str(truncated))
            variants = [(str(r["chrom"]), int(r["pos"]), str(r["ref"]), str(r["alt"]), str(r["id"]))
                        for _, r in vdf.iterrows()]
        else:
            variants = [("chr7", 140753336, "A", "T", "BRAF_V600E"),
                        ("chr7", 55191822, "T", "G", "EGFR_L858R"),
                        ("chr7", 140753335, "C", "G", "BRAF_V600_syn")]

        set_status("scoring")
        rows = []
        for chrom, pos1, ref, alt, vid in variants:
            rec = None
            try:
                chrom = chrom if chrom.startswith("chr") else "chr" + chrom  # FASTA/GENCODE are chr-prefixed
                rec = resolve(chrom, pos1, ref, alt)
                if rec is None:
                    rows.append({"id": vid, "chrom": chrom, "pos": pos1, "ref": ref, "alt": alt,
                                 "error": "unresolved (no coding transcript)"}); continue
                sc = score(rec)
                row = {"id": vid, "chrom": chrom, "pos": pos1, "ref": ref, "alt": alt,
                       "gene": rec["gene"], "transcript": rec["transcript"], "strand": rec["strand"],
                       "codon_idx": rec["codon_idx"], "ref_codon": rec["ref_codon"],
                       "alt_codon": rec["alt_codon"], "ref_matches": rec["ref_matches"]}
                if sc is None:
                    row["error"] = "unscored (CDS too long / non-ACGT)"
                else:
                    row["ref_ll"], row["alt_ll"], row["codonfm_llr"] = (round(sc[0], 4), round(sc[1], 4), round(sc[2], 4))
                rows.append(row)
            except Exception as e:  # noqa: BLE001
                rows.append({"id": vid, "chrom": chrom, "pos": pos1, "ref": ref, "alt": alt,
                             "error": f"{type(e).__name__}: {e}"})

        res = pd.DataFrame(rows)
        print(res.to_string(index=False))
        spark.createDataFrame(res.astype(str)).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(OUTPUT_TABLE)
        n_scored = int(res["codonfm_llr"].notna().sum()) if "codonfm_llr" in res else 0
        mlflow.log_metric("n_variants", len(res))
        mlflow.log_metric("n_scored", n_scored)
        mlflow.set_tag("output_table", OUTPUT_TABLE)
        set_status("complete")
        print(f"wrote {len(res)} rows ({n_scored} scored) to {OUTPUT_TABLE}")
except Exception as _e:
    set_status("failed")
    try:
        MlflowClient().set_tag(mlflow.active_run().info.run_id, "failure_reason", str(_e)[:500])
    except Exception:
        pass
    raise
