# Codon Optimization (CodonFM)

## Introduction

Codon Optimization turns a **protein** into a **codon-optimized DNA coding sequence (CDS)** — the gene you
actually synthesize and express — using NVIDIA **CodonFM** (Encodon-5B, the base random-masking checkpoint).
It bridges protein design to the bench: a designed antibody, enzyme, or de-novo protein still needs a
*make-able* gene, and the choice of synonymous codons materially affects how well a cell expresses it.

Unlike rule-of-thumb codon tables, CodonFM scores a CDS the way a language model scores a sentence, so the
optimizer can prefer codon choices the model finds most natural **while keeping the protein identical**.

## What It Achieves

- Back-translates each protein and swaps **synonymous** codons to maximize CodonFM's masked
  **pseudo-log-likelihood (PLL)** — a sequence-expressibility proxy — with the encoded protein held exactly.
- Reports the **PLL gain** (optimized − naive), how many codons changed, GC% before/after, and a
  protein-identity check, plus the optimized CDS itself (copy / FASTA download).
- Writes a results table and logs the run to MLflow for later retrieval.

## How to Use

1. Navigate to **Large Molecule > Codon Optimization**.
2. Optionally give an **input proteins table** (`catalog.schema.table` with columns `id, protein_sequence`).
   **Leave it blank** to optimize a built-in demo VHH protein.
3. Optionally set an **output table** (defaults to `<catalog>.<schema>.codon_optimization_results`).
4. Choose the **target expression host** (recorded with the run; optimization is currently host-agnostic —
   it uses the model's learned codon preferences).
5. Set the MLflow **Experiment** / **Run name** (pre-filled).
6. Click **Run optimization** — a serverless-GPU (H100) job loads CodonFM and optimizes each protein.
7. When the run reaches **complete** in *Search Past Runs*, click **View** to see the ranked results and
   copy / download the optimized CDS.

### Inputs

| Field | Description | Default |
|-------|-------------|---------|
| Input proteins table | Proteins to optimize (`id, protein_sequence`) | *(blank → built-in demo VHH)* |
| Output table | Destination Delta table | `<cat>.<sch>.codon_optimization_results` |
| Target expression host | Expression host (advisory; recorded with the run) | `mammalian` |
| MLflow Experiment | Experiment the run logs to | `gwb_codon_optimization` |
| Run name | Run name for this batch | `codon_optimization_<timestamp>` |

### Outputs

- **Optimized proteins table** — per protein: `host`, `n_codons`, `n_changed`, `protein_preserved`,
  `pll_naive`/`pll_optimized`/`pll_gain`, `seq_likelihood_naive`/`seq_likelihood_optimized`,
  `gc_naive`/`gc_optimized`, and the `optimized_cds`; ranked by `pll_gain` descending.
- **MLflow run** — tagged `feature='codon_optimization'`, metrics `n_proteins` / `n_optimized` /
  `mean_pll_gain`, with the result table recorded in the `output_table` tag.

## How It's Implemented

```
protein sequence
   └─► naive back-translation (one codon per residue)
   └─► CodonFM Encodon-5B: mask each codon, read synonymous-codon logits,
   │                       pick the most-likely synonymous codon (2 passes)
   └─► masked PLL scorer re-scores naive vs optimized  → pll_gain
   └─► protein-identity check + GC% + optimized CDS → results table + MLflow run
```

The optimizer only ever swaps **synonymous** codons, so the encoded protein is guaranteed unchanged (verified
per protein). Scoring uses **masked PLL** (mask each codon, sum the log-probability of the actual codon) — the
correct discriminator for synonymous choices, since the bidirectional model's *unmasked* sequence likelihood
"leaks" the input codon. The base Encodon-5B checkpoint is used here (the CDWT checkpoint is reserved for
variant effect in **Variant Scoring**).

### Key Files

- `modules/core/app/backend/app/routers/large_molecule.py` — `/codon_optimization/{start,search,results}`
- `modules/core/app/backend/app/services/codon_optimization.py` — `start_codon_optimization`, `search_codon_optimization`, `pull_codon_optimization_results`
- `modules/core/app/frontend/src/components/CodonOptimizationTab.tsx` — the form, search, and ranked results dialog
- `modules/large_molecule/codon_optimization/codon_optimization_v1` — the batch job (CodonFM back-translation + PLL optimization)

### Dependencies

- CodonFM Encodon-5B weights (staged to the shared `codonfm_weights` Volume; batch model, no serving endpoint)
