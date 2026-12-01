# CodonFM Codon-Optimization — Build Plan

Status: **PLAN / not started.** Local working doc (untracked; not committed to the public repo unless we decide to).
Date: 2026-11-30. Target workspace for prototyping: FEVM (`fevm-srijit-nair`, catalog `srijit_nair`).

## 1. Goal & scientific rationale

Add a **standalone "Codon Optimization" tab** to Genesis Workbench that turns a *designed protein* (amino-acid
sequence) into an **expression-optimized, orderable DNA coding sequence (CDS)**, scored for manufacturability —
using **NVIDIA CodonFM (Encodon)**.

Why it's needed: a protein-design workflow (RFD4 antibody/vaccine, Proteina enzyme, ProteinMPNN inverse folding,
Boltz ligand binder) outputs an *amino-acid sequence* — a blueprint, not a molecule. To physically make it you
must express it in cells, and cells read **DNA**. The amino-acid sequence doesn't pin down the DNA (synonymous
codons), so you must *choose* a wording — and the choice drives expression/yield without changing the protein.
Codon optimization = choosing the DNA wording that expresses best in a chosen host. This is the
**design → make-able** bridge, and it's **protein-agnostic** → build once, serve every design workflow.

## 2. CodonFM facts that shape the build (grounded from the model card)

- **Encodon** = BERT-style **codon-level masked LM**; sizes 80M / 600M / 1B / **5B** (`nvidia/CodonFM-Encodon-5B-v1`).
  Trained on 131M CDS across 22k species.
- **Custom codebase**, NOT `transformers`: `from src.inference.encodon import EncodonInference`; `task_type ∈
  {mutation_prediction, embedding_prediction}`. GWB serving ⇒ vendor their `src/` + deps (code_paths/env_pack),
  not an off-the-shelf HF pipeline.
- **Heavy: 4.85B params, FP32 ≈ 19.4 GB, "plan for a 40 GB card," tested on A100 (Ampere/Hopper).** On FEVM ⇒
  **serverless-GPU H100** (GPU quota blocks classic GPU).
- Documented outputs: per-position **codon probability distribution** (masked), **variant LLR** (`mutation_prediction`),
  **embeddings** `(N, 4096)` `[CLS]` (`embedding_prediction`). The expression path is **embeddings → light
  regressor** (their notebooks 4/5/6: riboNN, mRFP expression, mRNA stability). **No off-the-shelf codon optimizer
  or full-distribution API in the card** — those live in the repo notebooks/source (must confirm during prototype).
- Context: **2,046 codons** (~2,046 aa) — fits any antibody/VHH and virtually all enzymes.
- **License:** code Apache-2.0; **weights = NVIDIA Open Model License** (record per-model, like HLAIIPred).

## 3. Two capabilities (both delivered inside the tab)

- **A — Expressibility score.** For each input candidate: back-translate AA → a starting CDS → CodonFM
  `embedding_prediction` → light regressor → normalized **translation-efficiency / protein-yield** score. (NVIDIA's
  own documented, SOTA-cited method.)
- **B — Codon optimization.** Constrained masked-LM decoding over **synonymous** codons (protein held fixed) +
  manufacturability filters (GC%, no restriction sites / homopolymers / repeats) → an **express-ready CDS**.
  Context-aware, so better than classic fixed-frequency (CAI) optimizers. A validates B (score the optimized CDS).

## 4. Why a standalone tab fed by previous runs (the chosen design)

- It **is** GWB's canonical **batch-workflow pattern** (`SKILL_GENESIS_WORKBENCH_BATCH_WORKFLOW_PATTERN.md`):
  orchestrator job → registration job → dispatcher (MLflow pre-create) → `RunSearchSection` → result dialog.
- **Decouples** optimization from every design tab → one build serves antibody/enzyme/vaccine/inverse-folding/binder.
- **Input from previous runs:** every design workflow logs its designs to MLflow with discovery tags
  (`origin=genesis_workbench`, `feature=<x>`, `created_by=<email>`). The tab searches *design* runs, user picks a run
  + the designed sequence(s). Three input modes: **prior run · paste · Volume file** (reuse the shipped
  `ReadFromVolume` control).
- **Bonus — no standing 5B endpoint.** A codon-opt run is a batch job, so the orchestrator **loads CodonFM-5B
  on serverless H100 on demand** and shuts down — no always-on H100 cost / idle-endpoint reaping.

## 5. The five layers (named for this feature)

1. **Orchestrator job** `run_codon_optimization` (serverless H100): read selected AA seq(s) + host → CodonFM
   optimize loop (B) + expressibility score (A) → write optimized CDS (FASTA/GenBank) + metrics to MLflow.
   `job_status` stages: `submitted → started → loading_model → optimizing → scoring → complete/failed`.
2. **Registration job** `register_codon_optimization_job`: persist orchestrator job id to `settings`; grant app SP
   `CAN_MANAGE_RUN`.
3. **Dispatcher** `modules/core/app/.../codon_optimization_tools.py`: resolve input (source run / paste / Volume),
   pre-create MLflow run with the four discovery tags, launch; search helpers (`search_*_by_run_name/experiment_name`)
   with the shared progress-dots + `_format_search_runs`; re-pin MLflow tracking/registry URIs at every entry point.
4. **`CodonOptimizationTab.tsx`** + router: source-run picker + paste/Volume input, **host selector**, dispatch
   (DispatchSuccess), `RunSearchSection` (own runs), result dialog.
5. **Result dialog:** downloadable optimized gene(s) + QC metrics — expression/TE score, GC%, CAI, bad-motif check,
   and the **"back-translates to the identical protein"** guarantee. (VHH = 1 gene; full IgG = H+L.)

## 6. The one real wiring detail — sequence extractor

Each source workflow stashes sequences differently in MLflow. Need a small **per-source adapter**:
`selected run → list of (id, aa_sequence)`. **Start with antibody** (format known, it's the pilot); then enzyme,
inverse-folding, vaccine, binder. Consider standardizing a `designs.fasta` convention so new workflows are free.

## 7. Host targeting

Per-source default, user-overridable: **antibody/VHH → mammalian (CHO/HEK, human-like)**; **enzyme → E. coli / yeast**.
Base CodonFM is cross-species, so true host optimization needs steering/filtering to the host's context (or a
fine-tuned head). **MVP = host-agnostic** (raw CodonFM naturalness/LL), add host targeting once plumbing works.
Note: don't confuse this with GWB's existing **Enzyme Optimization** (optimizes the protein's *function*) — codon
optimization optimizes the *DNA for expression*; complementary layers.

## 8. Step 0 — de-risk prototype first (throwaway GPU job, like the DiscoTope epitope flow)

Before touching GWB code, prove the unproven piece in a `/tmp` notebook on serverless H100:
1. Load `CodonFM-Encodon-5B-v1` via `EncodonInference` (vendor `src/`, bake weights).
2. Confirm `embedding_prediction` + `mutation_prediction` on a **real designed VHH CDS**.
3. Find the **per-codon-distribution** path in the repo source/notebooks.
4. Prove a **constrained synonymous codon-optimization loop** + expressibility score; sanity-check GC/CAI + protein
   identity. Also evaluate **5B vs a smaller Encodon** (serving/latency economics for the batch job).
Then wrap in the tab, copying wiring from the **enzyme_optimization** reference stack.

## 9. Open decisions

- Model size: 5B (linked) vs 600M/1B (far cheaper to run) — settle in the prototype.
- Output completeness: minimal CDS vs full expression construct (signal peptide + Kozak + vector context).
- Module placement: `large_molecule/codon_optimization` (cross-cutting) vs new top-level.
- Validation: in-silico only (CodonFM expression score + CAI/GC/motifs); wet-lab titer is ground truth.
- Whether to also add the **expressibility axis (A)** live inside each design tab later (needs a standing endpoint).

## 10. References

- `claude_skills/SKILL_GENESIS_WORKBENCH_BATCH_WORKFLOW_PATTERN.md` (the five layers + anti-patterns).
- Reference impl to copy: **enzyme_optimization** stack (dispatcher/search/dialog) + OpenFold3 (search UX) + genomics (pre-create).
- Shipped `ReadFromVolume` control (`modules/core/app/frontend/src/components/ReadFromVolume.tsx`) for the Volume input mode.
- Model card: `https://huggingface.co/nvidia/CodonFM-Encodon-5B-v1`; repo `NVIDIA-BioNeMo/CodonFM`.
- Related memory: `gwb-epitope-suggest-discotope` (GPU-job prototype recipe), `gwb-which-model-per-workflow`.

## Second integration (separate, TBD): a Genomics workflow

CodonFM's **synonymous-variant effect scoring** (`mutation_prediction` LLR; NVIDIA fine-tuned 1B on ClinVar
synonymous + DDD de-novo) is the natural fit for a **genomics variant-annotation** workflow — add a CodonFM
pathogenicity/LLR column to synonymous/coding variants. Scope after the antibody tab lands.
