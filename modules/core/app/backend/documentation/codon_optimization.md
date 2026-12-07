# Codon Optimization (CodonFM)

## Introduction

Codon Optimization turns a **protein** into a **codon-optimized DNA coding sequence (CDS)** — the gene you
actually synthesize and express — using NVIDIA **CodonFM** (Encodon-5B, the base random-masking checkpoint).
It bridges protein design to the bench: a designed antibody, enzyme, or de-novo protein still needs a
*make-able* gene, and the choice of synonymous codons materially affects how well a cell expresses it.

Unlike a static codon-usage table, CodonFM scores a CDS the way a language model scores a sentence — so it can
prefer codon choices that are **plausible in context**. You then **blend** that with your target host's
codon-usage preference, keeping the protein identical.

## What It Achieves

- Back-translates each protein and swaps **synonymous** codons only — the encoded protein is held exactly
  (verified per protein).
- Balances two signals via a **host weight λ** (0 → pure CodonFM context; 1 → pure host codon usage / max-CAI;
  in between → both): CodonFM's masked **pseudo-log-likelihood (PLL)** for context plausibility, and the
  host's **codon-usage adaptiveness (CAI)**.
- Reports **PLL gain** (optimized − naive) and **CAI** (naive → optimized), plus codons changed, GC% before/
  after, a protein-identity check, and the optimized CDS (copy / FASTA / an inline codon viewer that
  highlights exactly which codons were swapped).
- Writes a results table and logs the run to MLflow for later retrieval.

## How to Use

1. Navigate to **Large Molecule > Codon Optimization**.
2. Provide proteins one of three ways:
   - an **input proteins table** (`catalog.schema.table` with columns `id, protein_sequence`),
   - **pick a prior design run** — an Antibody Design or Guided Enzyme Optimization run; its designed
     sequences are pulled into a table for you, or
   - **leave it blank** to optimize a built-in demo VHH protein.
3. Optionally set an **output table** (defaults to `<catalog>.<schema>.codon_optimization_results`).
4. Choose the **target expression host** (E. coli / S. cerevisiae / human) and the **host weight λ** slider.
5. Set the MLflow **Experiment** / **Run name** (pre-filled).
6. Click **Run optimization** — a serverless-GPU (H100) job loads CodonFM and optimizes each protein.
7. When the run reaches **complete** in *Search Past Runs*, click **View** to see the ranked results: a
   naive→optimized **PLL dumbbell** (ordered best-scoring iteration first), the per-protein table (PLL + CAI +
   GC%), and a **codon viewer** that highlights the swapped codons. Copy / download the optimized CDS.

### Inputs

| Field | Description | Default |
|-------|-------------|---------|
| Input proteins table | Proteins to optimize (`id, protein_sequence`) | *(blank → built-in demo VHH)* |
| Pick a prior design run | Pull designed sequences from an Antibody / Enzyme run | *(optional)* |
| Output table | Destination Delta table | `<cat>.<sch>.codon_optimization_results` |
| Target expression host | Codon-usage reference (E. coli K-12 / S. cerevisiae / human) | `mammalian` (human) |
| Host weight λ | 0 = pure CodonFM context · 1 = pure host usage (max-CAI) | `0.5` |
| MLflow Experiment | Experiment the run logs to | `gwb_codon_optimization` |
| Run name | Run name for this batch | `codon_optimization_<timestamp>` |

### Outputs

- **Optimized proteins table** — per protein: `host`, `host_weight`, `n_codons`, `n_changed`,
  `protein_preserved`, `pll_naive`/`pll_optimized`/`pll_gain`, `cai_naive`/`cai_optimized`/`cai_gain`,
  `seq_likelihood_naive`/`seq_likelihood_optimized`, `gc_naive`/`gc_optimized`, and the
  `naive_cds`/`optimized_cds`; ranked by PLL gain (best-scoring iteration first).
- **Result view** — stat tiles (PLL gain · CAI · codons changed · protein identity · GC%), a
  naive→optimized PLL dumbbell, and a codon viewer highlighting codons swapped vs the naive back-translation.
- **MLflow run** — tagged `feature='codon_optimization'`, with the result table recorded in the
  `output_table` tag.

## How It's Implemented

```
protein sequence
   └─► naive back-translation (one synonymous codon per residue)
   └─► per codon: score the synonyms with CodonFM (mask the codon, read logits)
   │              AND with the host codon-usage adaptiveness; min-max normalize each
   │              within the synonym set; pick argmax of (1-λ)·model + λ·host (2 passes)
   └─► masked PLL re-scores naive vs optimized → pll_gain ; CAI (geomean of host w) → cai_gain
   └─► protein-identity check + GC% + naive/optimized CDS → results table + MLflow run
```

The optimizer only ever swaps **synonymous** codons, so the encoded protein is guaranteed unchanged. Context
scoring uses **masked PLL** (mask each codon, sum the log-probability of the actual codon) — the correct
discriminator for synonymous choices, since the bidirectional model's *unmasked* sequence likelihood "leaks"
the input codon. Host adaptiveness uses `w(c) = freq(c)/max(freq in the amino acid's synonyms)` from a
vendored **Kazusa-derived codon-usage table** (E. coli K-12 / S. cerevisiae / human) — baked into the job, not
downloaded. The **base** Encodon-5B checkpoint is used here (the CDWT checkpoint is reserved for variant effect
in **Variant Scoring**).

### Key Files

- `modules/core/app/backend/app/routers/large_molecule.py` — `/codon_optimization/{start,search,results,design_runs,materialize}`
- `modules/core/app/backend/app/services/codon_optimization.py` — dispatch/search/results + the design-run picker (`list_design_runs`, `materialize_design_run`)
- `modules/core/app/frontend/src/components/CodonOptimizationTab.tsx` — form (host + λ), picker, PLL dumbbell, codon viewer
- `modules/large_molecule/codon_optimization/codon_optimization_v1` — the batch job (back-translation + CodonFM/host-blended optimization + CAI; the vendored host codon-usage table lives in `01_run_codon_optimization.py`)

### Dependencies

- CodonFM Encodon-5B (base) weights — staged to the shared `codonfm_weights` Volume (batch model, no serving endpoint)
- Host codon-usage tables — vendored in the orchestrator (Kazusa-derived; no download)
