# Databricks notebook source
# MAGIC %md
# MAGIC # CodonFM codon optimization (orchestrator) — serverless H100
# MAGIC For each designed protein: back-translate to a CDS, then run CodonFM (**base Encodon-5B**) masked
# MAGIC synonymous-decode optimization — per codon, pick the synonymous codon the model finds most likely in
# MAGIC context (protein held fixed). Reports the masked **pseudo-log-likelihood** gain (expressibility proxy;
# MAGIC the discriminative metric the optimizer maximizes) + NVIDIA's documented unmasked "sequence likelihood"
# MAGIC for parity, + GC% + protein-identity. Emits an express-ready, codon-optimized CDS table.
# MAGIC Validated recipe: xformers→SDPA monkeypatch; pad token length to a multiple of 8.

# COMMAND ----------
# MAGIC %pip install -q "lightning==2.6.6" "torchmetrics==1.9.0" "transformers==5.19.0" \
# MAGIC   "safetensors==0.8.0" "einops==0.8.2" "peft==0.21.2" "xformers==0.0.35" "fiddle==0.3.0" "mlflow==2.22.0"

# COMMAND ----------
dbutils.library.restartPython()

# COMMAND ----------
dbutils.widgets.text("catalog", "genesis_workbench", "Catalog")
dbutils.widgets.text("schema", "genesis_schema", "Schema")
dbutils.widgets.text("codonfm_model_volume", "codonfm_weights", "Shared CodonFM weights Volume")
dbutils.widgets.text("weights_file", "CodonFM-Encodon-5B-v1.safetensors", "Weights file (base 5B)")
dbutils.widgets.text("codonfm_git_url", "https://github.com/NVIDIA-BioNeMo/CodonFM", "CodonFM source repo")
dbutils.widgets.text("input_table", "", "Input proteins table (catalog.schema.table; id,protein_sequence)")
dbutils.widgets.text("output_table", "", "Output Delta table (default <cat>.<sch>.codon_optimization_results)")
dbutils.widgets.text("host", "mammalian", "Target expression host (currently host-agnostic)")
dbutils.widgets.text("user_email", "a@b.com", "User email")
dbutils.widgets.text("run_id", "run", "MLflow run id (pre-created by dispatcher; empty = create)")

W = {k: dbutils.widgets.get(k) for k in
     ["catalog", "schema", "codonfm_model_volume", "weights_file", "codonfm_git_url",
      "input_table", "output_table", "host", "user_email", "run_id"]}
CAT, SCH = W["catalog"], W["schema"]
OUTPUT_TABLE = W["output_table"] or f"{CAT}.{SCH}.codon_optimization_results"

# COMMAND ----------
import os, sys, json, traceback, urllib.request, tarfile, subprocess
import mlflow
from mlflow.tracking import MlflowClient
mlflow.set_tracking_uri("databricks")

_run_id = W["run_id"] if W["run_id"] and W["run_id"] != "run" else None
if _run_id:
    _ctx = mlflow.start_run(run_id=_run_id)
else:
    mlflow.set_experiment(f"/Users/{W['user_email']}/codon_optimization")
    _ctx = mlflow.start_run(run_name="codon_optimization")

def set_status(s):
    try:
        MlflowClient().set_tag(mlflow.active_run().info.run_id, "job_status", s)
    except Exception:
        pass

# COMMAND ----------
try:
    with _ctx:
        for k, v in [("origin", "genesis_workbench"), ("feature", "codon_optimization"),
                     ("created_by", W["user_email"]), ("job_status", "started")]:
            mlflow.set_tag(k, v)
        mlflow.log_param("host", W["host"])

        # ---- CodonFM source + torch SDPA (pip xformers has no CUDA ops / rejects fp32) ----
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
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=(p or 0.0),
                                                  scale=scale).transpose(1, 2).contiguous()
        xops.memory_efficient_attention = _sdpa

        # ---- load base CodonFM-5B from the codonfm Volume ----
        set_status("loading_model")
        wdir = f"/Volumes/{CAT}/{SCH}/{W['codonfm_model_volume']}/weights"
        local = "/tmp/w"; os.makedirs(local, exist_ok=True)
        for fn in (W["weights_file"], "config.json"):
            if not os.path.exists(os.path.join(local, fn)):
                subprocess.run(["cp", os.path.join(wdir, fn), os.path.join(local, fn)], check=True)
        from src.inference.encodon import EncodonInference
        from src.tokenizer import Tokenizer
        m = EncodonInference(model_path=os.path.join(local, W["weights_file"]),
                             task_type="masked_language_modeling")
        m.configure_model(); m = m.to("cuda").eval()
        tok = Tokenizer()
        cod2id = {c: tok.encoder[c] for c in tok.codons}
        c2a = dict(tok.codon_to_aa)
        syn = {}
        for c, aa in c2a.items():
            syn.setdefault(aa, []).append(c)
        pad8 = lambda L: ((L + 7) // 8) * 8
        MAXC = 2040

        def masked_logits(codon_ids, positions, n):
            real = n + 2; L = pad8(real)
            attn = [1] * real + [0] * (L - real)
            out = {}
            B = 16
            for s in range(0, len(positions), B):
                chunk = positions[s:s + B]
                rows = []
                for p in chunk:
                    row = [tok.cls_token_id] + list(codon_ids) + [tok.sep_token_id] + [tok.pad_token_id] * (L - real)
                    row[p + 1] = tok.mask_token_id
                    rows.append(row)
                ii = torch.tensor(rows).to("cuda")
                aa = torch.tensor([attn] * len(chunk)).to("cuda")
                with torch.no_grad():
                    lg = F.log_softmax(m.model({"input_ids": ii, "attention_mask": aa}).logits.float(), dim=-1)
                for bi, p in enumerate(chunk):
                    out[p] = lg[bi, p + 1, :].cpu()
            return out

        def pll(codon_ids, n):
            lg = masked_logits(codon_ids, list(range(n)), n)
            return float(sum(lg[p][codon_ids[p]].item() for p in range(n)))

        def seq_likelihood(codon_ids, n):
            real = n + 2; L = pad8(real)
            ids = [tok.cls_token_id] + list(codon_ids) + [tok.sep_token_id] + [tok.pad_token_id] * (L - real)
            attn = [1] * real + [0] * (L - real)
            b = {"input_ids": torch.tensor(ids).unsqueeze(0).to("cuda"),
                 "attention_mask": torch.tensor(attn).unsqueeze(0).to("cuda")}
            return float(m.predict_fitness(b).fitness[0])

        def gc(codon_ids):
            s = "".join(tok.decoder[i] for i in codon_ids)
            return round(100.0 * sum(ch in "GC" for ch in s) / len(s), 1)

        def optimize(protein):
            prot = protein.strip().upper()
            if not all(a in syn for a in prot):
                return {"error": f"non-standard residues: {sorted(set(a for a in prot if a not in syn))}"}
            if len(prot) > MAXC:
                return {"error": f"protein {len(prot)} aa > {MAXC}-codon context (chunked optimization is future)"}
            n = len(prot)
            naive = [cod2id[sorted(syn[a])[0]] for a in prot]
            cur = list(naive)
            for _pass in range(2):
                lg = masked_logits(cur, list(range(n)), n)
                for p in range(n):
                    cur[p] = cod2id[max(syn[prot[p]], key=lambda c: lg[p][cod2id[c]].item())]
            opt_prot = "".join(c2a[tok.decoder[i]] for i in cur)
            pn, po = pll(naive, n), pll(cur, n)
            return {
                "n_codons": n, "n_changed": int(sum(a != b for a, b in zip(naive, cur))),
                "protein_preserved": opt_prot == prot,
                "pll_naive": round(pn, 3), "pll_optimized": round(po, 3), "pll_gain": round(po - pn, 3),
                "seq_likelihood_naive": round(seq_likelihood(naive, n), 4),
                "seq_likelihood_optimized": round(seq_likelihood(cur, n), 4),
                "gc_naive": gc(naive), "gc_optimized": gc(cur),
                "naive_cds": "".join(tok.decoder[i] for i in naive),
                "optimized_cds": "".join(tok.decoder[i] for i in cur),
            }

        # ---- inputs: table (id, protein_sequence), else an inline demo VHH ----
        if W["input_table"]:
            pdf = spark.table(W["input_table"]).toPandas()
            proteins = [(str(r.get("id", i)), str(r["protein_sequence"])) for i, r in pdf.iterrows()]
        else:
            proteins = [("demo_VHH",
                         "QVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGR"
                         "FTISRDNSKNTLYLQMNSLRAEDTAVYYCAKDIQYYDYWGQGTLVTVSS")]

        set_status("optimizing")
        import pandas as pd
        rows = []
        for pid, seq in proteins:
            try:
                r = optimize(seq); r.update({"id": pid, "host": W["host"]}); rows.append(r)
            except Exception as e:  # noqa: BLE001
                rows.append({"id": pid, "host": W["host"], "error": f"{type(e).__name__}: {e}"})

        res = pd.DataFrame(rows)
        print(res.drop(columns=[c for c in ("optimized_cds",) if c in res], errors="ignore").to_string(index=False))
        spark.createDataFrame(res.astype(str)).write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(OUTPUT_TABLE)
        n_ok = int(res["pll_gain"].notna().sum()) if "pll_gain" in res else 0
        if "pll_gain" in res and n_ok:
            mlflow.log_metric("mean_pll_gain", float(res["pll_gain"].dropna().astype(float).mean()))
        mlflow.log_metric("n_proteins", len(res))
        mlflow.log_metric("n_optimized", n_ok)
        mlflow.set_tag("output_table", OUTPUT_TABLE)
        set_status("complete")
        print(f"wrote {len(res)} rows ({n_ok} optimized) to {OUTPUT_TABLE}")
except Exception as _e:
    set_status("failed")
    try:
        MlflowClient().set_tag(mlflow.active_run().info.run_id, "failure_reason", str(_e)[:500])
    except Exception:
        pass
    raise
