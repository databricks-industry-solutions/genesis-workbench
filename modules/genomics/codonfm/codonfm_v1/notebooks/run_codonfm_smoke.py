# Databricks notebook source
# MAGIC %md
# MAGIC # CodonFM Encodon-5B — smoke / validate (serverless H100)
# MAGIC Restores the Volume-staged Encodon-5B, loads it via `EncodonInference`, and runs a tiny
# MAGIC **mutation** (masked ref/alt codon LLR) + **fitness** predict to confirm the batch model works.
# MAGIC This is the reusable "load CodonFM from the model Volume" entry point the real batch workflows
# MAGIC (variant scoring, codon optimization) copy. Logs a run to MLflow.
# MAGIC
# MAGIC Gotchas (validated): the pip `xformers` has no CUDA ops + rejects fp32 → monkeypatch its
# MAGIC `memory_efficient_attention` to torch SDPA; `mha.py` asserts seq-len % 8 == 0 → pad to a multiple of 8.

# COMMAND ----------
# MAGIC %pip install -q "lightning==2.6.6" "torchmetrics==1.9.0" "transformers==5.19.0" \
# MAGIC   "safetensors==0.8.0" "einops==0.8.2" "peft==0.21.2" "xformers==0.0.35" "fiddle==0.3.0"

# COMMAND ----------
dbutils.library.restartPython()

# COMMAND ----------
dbutils.widgets.text("catalog", "genesis_workbench", "Catalog")
dbutils.widgets.text("schema", "genesis_schema", "Schema")
dbutils.widgets.text("model_volume", "codonfm_weights", "Shared CodonFM weights Volume")
dbutils.widgets.text("user_email", "a@b.com", "User email")
dbutils.widgets.text("hf_weights_file", "CodonFM-Encodon-5B-v1.safetensors", "Weights file")
dbutils.widgets.text("codonfm_git_url", "https://github.com/NVIDIA-BioNeMo/CodonFM", "CodonFM source repo")

CATALOG = dbutils.widgets.get("catalog")
SCHEMA = dbutils.widgets.get("schema")
VOLUME = dbutils.widgets.get("model_volume")
USER_EMAIL = dbutils.widgets.get("user_email")
WEIGHTS_FILE = dbutils.widgets.get("hf_weights_file").strip()
GIT_URL = dbutils.widgets.get("codonfm_git_url").strip()

# COMMAND ----------
import os, sys, time, json, shutil, subprocess, traceback, urllib.request, tarfile
diag = {"stage": "start", "errors": {}}

import torch
diag["torch"] = torch.__version__
diag["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None

def stage(name, fn):
    diag["stage"] = name
    try:
        return fn()
    except Exception as e:
        diag["errors"][name] = f"{type(e).__name__}: {e}\n" + traceback.format_exc()[-1800:]
        return None

# --- clone CodonFM source (src.* import root) ---
def _repo():
    tgz = "/tmp/codonfm.tgz"
    url = GIT_URL.replace("github.com", "codeload.github.com").rstrip("/") + "/tar.gz/refs/heads/main"
    urllib.request.urlretrieve(url, tgz)
    with tarfile.open(tgz) as t:
        t.extractall("/tmp/codonfm_repo")
    root = next(os.path.join("/tmp/codonfm_repo", d) for d in os.listdir("/tmp/codonfm_repo")
                if os.path.isdir(os.path.join("/tmp/codonfm_repo", d)))
    sys.path.insert(0, root)
    return root
diag["repo_root"] = stage("stage_repo", _repo)

# --- restore weights from the Volume to local disk (safetensors load is faster off local) ---
def _restore():
    vol = f"/Volumes/{CATALOG}/{SCHEMA}/{VOLUME}/weights"
    local = "/tmp/encodon_5b"
    os.makedirs(local, exist_ok=True)
    for fn in (WEIGHTS_FILE, "config.json"):
        src, dst = os.path.join(vol, fn), os.path.join(local, fn)
        if not os.path.exists(dst):
            subprocess.run(["cp", src, dst], check=True)
    diag["weights_bytes"] = os.path.getsize(os.path.join(local, WEIGHTS_FILE))
    return local
diag["weights_dir"] = stage("restore_weights", _restore)

# --- route attention through torch SDPA (pip xformers has no CUDA ops / rejects fp32) ---
def _patch():
    import torch.nn.functional as F
    import xformers.ops as xops
    def _sdpa(query, key, value, attn_bias=None, p=0.0, op=None, scale=None, **kw):
        q, k, v = (t.transpose(1, 2) for t in (query, key, value))
        mask = attn_bias.to(q.dtype) if isinstance(attn_bias, torch.Tensor) else None
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, dropout_p=(p or 0.0), scale=scale)
        return out.transpose(1, 2).contiguous()
    xops.memory_efficient_attention = _sdpa
    return True
diag["attention_patched"] = bool(stage("patch_attention", _patch))

# --- load model ---
state = {}
def _load():
    from src.inference.encodon import EncodonInference
    from src.tokenizer import Tokenizer
    ckpt = os.path.join(diag["weights_dir"], WEIGHTS_FILE)
    t0 = time.time()
    m = EncodonInference(model_path=ckpt, task_type="mutation_prediction")
    m.configure_model(); m = m.to("cuda").eval()
    diag["model_load_s"] = round(time.time() - t0, 1)
    state["m"], state["t"] = m, Tokenizer()
    return True
diag["model_loaded"] = bool(stage("load_model", _load))

# --- tiny mutation (masked ref/alt LLR) + fitness predict ---
def _smoke():
    import numpy as np
    from src.data.preprocess.codon_sequence import process_item
    m, t = state["m"], state["t"]
    pad8 = lambda L: ((L + 7) // 8) * 8
    c2a = dict(t.codon_to_aa)
    syn = {}
    for codon, aa in c2a.items():
        syn.setdefault(aa, []).append(codon)
    cod2id = {c: t.encoder[c] for c in t.codons}

    PROT = "MASKGEELFTGVVPILVELDGDVNGHKF"           # 28-aa test peptide
    codons = [sorted(syn[a])[0] for a in PROT]       # naive back-translation
    cds = "".join(codons)

    # fitness of the whole CDS
    item = process_item(cds, context_length=pad8(len(codons) + 2), tokenizer=t)
    fb = {"input_ids": torch.tensor(item["input_ids"]).unsqueeze(0).to("cuda"),
          "attention_mask": torch.tensor(item["attention_mask"]).unsqueeze(0).to("cuda")}
    diag["fitness"] = round(float(m.predict_fitness(fb).fitness[0]), 4)

    # mutation at codon p: ref = current codon, alt = a different synonym (silent variant)
    p = 10
    ref_codon = codons[p]
    alts = [c for c in syn[PROT[p]] if c != ref_codon]
    alt_codon = alts[0] if alts else [c for c in t.codons if c != ref_codon][0]
    real_len = len(codons) + 2
    L = pad8(real_len)
    ids = [t.cls_token_id] + [cod2id[c] for c in codons] + [t.sep_token_id] + [t.pad_token_id] * (L - real_len)
    ids[p + 1] = t.mask_token_id                     # mask the mutated position (masked scoring)
    attn = [1] * real_len + [0] * (L - real_len)
    mb = {
        "input_ids": torch.tensor(ids).unsqueeze(0).to("cuda"),
        "attention_mask": torch.tensor(attn).unsqueeze(0).to("cuda"),
        "mutation_token_idx": torch.tensor([p + 1]).to("cuda"),
        "ref_codon_toks": torch.tensor([cod2id[ref_codon]]).to("cuda"),
        "alt_codon_toks": torch.tensor([cod2id[alt_codon]]).to("cuda"),
    }
    out = m.predict_mutation(mb)
    diag["mutation"] = {"codon_pos": p, "aa": PROT[p], "ref": ref_codon, "alt": alt_codon,
                        "ref_ll": round(float(out.ref_likelihoods[0]), 4),
                        "alt_ll": round(float(out.alt_likelihoods[0]), 4),
                        "llr": round(float(out.likelihood_ratios[0]), 4)}
    return True
if diag["model_loaded"]:
    stage("smoke", _smoke)

# --- log to MLflow ---
def _mlflow():
    import mlflow
    mlflow.set_tracking_uri("databricks")
    mlflow.set_experiment(f"/Users/{USER_EMAIL}/codonfm_smoke")
    with mlflow.start_run(run_name="codonfm_encodon5b_smoke"):
        mlflow.set_tag("origin", "genesis_workbench")
        mlflow.set_tag("feature", "codonfm_smoke")
        if "fitness" in diag:
            mlflow.log_metric("fitness", diag["fitness"])
        if "mutation" in diag:
            mlflow.log_metric("llr", diag["mutation"]["llr"])
        mlflow.log_param("weights_bytes", diag.get("weights_bytes"))
    return True
stage("mlflow", _mlflow)

print(json.dumps({k: v for k, v in diag.items() if k != "errors"}, indent=2, default=str))
if diag["errors"]:
    print("\n==== ERRORS ====\n", json.dumps(diag["errors"], indent=2)[:3500])

# COMMAND ----------
import json
dbutils.notebook.exit(json.dumps(diag, default=str)[:10000])
