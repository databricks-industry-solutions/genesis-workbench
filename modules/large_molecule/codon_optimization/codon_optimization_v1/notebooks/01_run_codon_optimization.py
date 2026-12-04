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
dbutils.widgets.text("host", "mammalian", "Target expression host (mammalian|e_coli|yeast)")
dbutils.widgets.text("host_weight", "0.5", "Host weight lambda 0..1 (0=pure CodonFM, 1=pure host codon usage)")
dbutils.widgets.text("user_email", "a@b.com", "User email")
dbutils.widgets.text("run_id", "run", "MLflow run id (pre-created by dispatcher; empty = create)")

W = {k: dbutils.widgets.get(k) for k in
     ["catalog", "schema", "codonfm_model_volume", "weights_file", "codonfm_git_url",
      "input_table", "output_table", "host", "host_weight", "user_email", "run_id"]}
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

        # ---- host alignment: vendored codon-usage fractions (Kazusa-derived, generated at
        # authoring time via python_codon_tables; NOT downloaded/staged — baked in here so the
        # module stays standalone). yeast = S. cerevisiae, mammalian = H. sapiens, e_coli = K-12.
        import json as _json, math as _math
        HOST_CUT = _json.loads(r'''{"e_coli": {"TAA": 0.64, "TAG": 0.07, "TGA": 0.29, "GCA": 0.21, "GCC": 0.27, "GCG": 0.36, "GCT": 0.16, "TGC": 0.56, "TGT": 0.44, "GAC": 0.37, "GAT": 0.63, "GAA": 0.69, "GAG": 0.31, "TTC": 0.43, "TTT": 0.57, "GGA": 0.11, "GGC": 0.41, "GGG": 0.15, "GGT": 0.34, "CAC": 0.43, "CAT": 0.57, "ATA": 0.07, "ATC": 0.42, "ATT": 0.51, "AAA": 0.76, "AAG": 0.24, "CTA": 0.04, "CTC": 0.1, "CTG": 0.5, "CTT": 0.1, "TTA": 0.13, "TTG": 0.13, "ATG": 1.0, "AAC": 0.55, "AAT": 0.45, "CCA": 0.19, "CCC": 0.12, "CCG": 0.53, "CCT": 0.16, "CAA": 0.35, "CAG": 0.65, "AGA": 0.04, "AGG": 0.02, "CGA": 0.06, "CGC": 0.4, "CGG": 0.1, "CGT": 0.38, "AGC": 0.28, "AGT": 0.15, "TCA": 0.12, "TCC": 0.15, "TCG": 0.15, "TCT": 0.15, "ACA": 0.13, "ACC": 0.44, "ACG": 0.27, "ACT": 0.16, "GTA": 0.15, "GTC": 0.22, "GTG": 0.37, "GTT": 0.26, "TGG": 1.0, "TAC": 0.43, "TAT": 0.57}, "yeast": {"TAA": 0.47, "TAG": 0.23, "TGA": 0.3, "GCA": 0.29, "GCC": 0.22, "GCG": 0.11, "GCT": 0.38, "TGC": 0.37, "TGT": 0.63, "GAC": 0.35, "GAT": 0.65, "GAA": 0.7, "GAG": 0.3, "TTC": 0.41, "TTT": 0.59, "GGA": 0.22, "GGC": 0.19, "GGG": 0.12, "GGT": 0.47, "CAC": 0.36, "CAT": 0.64, "ATA": 0.27, "ATC": 0.26, "ATT": 0.46, "AAA": 0.58, "AAG": 0.42, "CTA": 0.14, "CTC": 0.06, "CTG": 0.11, "CTT": 0.13, "TTA": 0.28, "TTG": 0.29, "ATG": 1.0, "AAC": 0.41, "AAT": 0.59, "CCA": 0.42, "CCC": 0.15, "CCG": 0.12, "CCT": 0.31, "CAA": 0.69, "CAG": 0.31, "AGA": 0.48, "AGG": 0.21, "CGA": 0.07, "CGC": 0.06, "CGG": 0.04, "CGT": 0.14, "AGC": 0.11, "AGT": 0.16, "TCA": 0.21, "TCC": 0.16, "TCG": 0.1, "TCT": 0.26, "ACA": 0.3, "ACC": 0.22, "ACG": 0.14, "ACT": 0.35, "GTA": 0.21, "GTC": 0.21, "GTG": 0.19, "GTT": 0.39, "TGG": 1.0, "TAC": 0.44, "TAT": 0.56}, "mammalian": {"TAA": 0.3, "TAG": 0.24, "TGA": 0.47, "GCA": 0.23, "GCC": 0.4, "GCG": 0.11, "GCT": 0.27, "TGC": 0.54, "TGT": 0.46, "GAC": 0.54, "GAT": 0.46, "GAA": 0.42, "GAG": 0.58, "TTC": 0.54, "TTT": 0.46, "GGA": 0.25, "GGC": 0.34, "GGG": 0.25, "GGT": 0.16, "CAC": 0.58, "CAT": 0.42, "ATA": 0.17, "ATC": 0.47, "ATT": 0.36, "AAA": 0.43, "AAG": 0.57, "CTA": 0.07, "CTC": 0.2, "CTG": 0.4, "CTT": 0.13, "TTA": 0.08, "TTG": 0.13, "ATG": 1.0, "AAC": 0.53, "AAT": 0.47, "CCA": 0.28, "CCC": 0.32, "CCG": 0.11, "CCT": 0.29, "CAA": 0.27, "CAG": 0.73, "AGA": 0.21, "AGG": 0.21, "CGA": 0.11, "CGC": 0.18, "CGG": 0.2, "CGT": 0.08, "AGC": 0.24, "AGT": 0.15, "TCA": 0.15, "TCC": 0.22, "TCG": 0.05, "TCT": 0.19, "ACA": 0.28, "ACC": 0.36, "ACG": 0.11, "ACT": 0.25, "GTA": 0.12, "GTC": 0.24, "GTG": 0.46, "GTT": 0.18, "TGG": 1.0, "TAC": 0.56, "TAT": 0.44}}''')
        _EPS = 1e-3
        def _w_table(host):
            """Relative adaptiveness w(c)=frac(c)/max(frac in aa family), in (0,1], best=1."""
            cut = HOST_CUT.get(host)
            if not cut:
                return None
            w = {}
            for aa, cods in syn.items():
                fr = {c: float(cut.get(c, 0.0)) for c in cods}
                mx = max(fr.values()) or 1.0
                for c in cods:
                    w[c] = max(fr[c], _EPS) / mx
            return w
        W_HOST = _w_table(W["host"])
        try:
            LAM = min(1.0, max(0.0, float(W["host_weight"])))
        except (TypeError, ValueError):
            LAM = 0.0
        if W_HOST is None:                      # unknown host → pure CodonFM
            LAM = 0.0
        print(f"[host] host={W['host']} lambda={LAM} table={'yes' if W_HOST else 'none'}")

        def cai(codon_ids):
            """Codon Adaptation Index vs the host = geomean of w over multi-codon residues."""
            if W_HOST is None:
                return None
            ws = [_math.log(W_HOST.get(tok.decoder[i], _EPS))
                  for i in codon_ids
                  if len(syn.get(c2a.get(tok.decoder[i], ""), [])) > 1]
            return round(_math.exp(sum(ws) / len(ws)), 4) if ws else None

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
                    S = syn[prot[p]]
                    if len(S) == 1 or LAM <= 0.0 or W_HOST is None:
                        # pure CodonFM: the context-most-plausible synonymous codon
                        cur[p] = cod2id[max(S, key=lambda c: lg[p][cod2id[c]].item())]
                        continue
                    # hybrid: blend the model's codon log-prob with host adaptiveness, each
                    # min-max normalized within this residue's synonym set so lambda is a clean
                    # model↔host dial. lambda=0 → pure model (above); lambda=1 → best host codon.
                    mv = {c: lg[p][cod2id[c]].item() for c in S}
                    mlo, mhi = min(mv.values()), max(mv.values())
                    mden = (mhi - mlo) or 1.0
                    hv = {c: W_HOST[c] for c in S}
                    hlo, hhi = min(hv.values()), max(hv.values())
                    hden = (hhi - hlo) or 1.0
                    cur[p] = cod2id[max(
                        S, key=lambda c: (1.0 - LAM) * ((mv[c] - mlo) / mden)
                                         + LAM * ((hv[c] - hlo) / hden))]
            opt_prot = "".join(c2a[tok.decoder[i]] for i in cur)
            pn, po = pll(naive, n), pll(cur, n)
            cn, co = cai(naive), cai(cur)
            return {
                "n_codons": n, "n_changed": int(sum(a != b for a, b in zip(naive, cur))),
                "protein_preserved": opt_prot == prot,
                "pll_naive": round(pn, 3), "pll_optimized": round(po, 3), "pll_gain": round(po - pn, 3),
                "seq_likelihood_naive": round(seq_likelihood(naive, n), 4),
                "seq_likelihood_optimized": round(seq_likelihood(cur, n), 4),
                "gc_naive": gc(naive), "gc_optimized": gc(cur),
                "host_weight": LAM,
                "cai_naive": cn, "cai_optimized": co,
                "cai_gain": (round(co - cn, 4) if (cn is not None and co is not None) else None),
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
