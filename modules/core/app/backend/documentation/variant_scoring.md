# Variant Scoring (CodonFM)

## Introduction

Variant Scoring ranks **coding** genetic variants by how disruptive they are, using NVIDIA **CodonFM**
(Encodon-5B-**CDWT**, the codon-weighted-masking checkpoint tuned for variant effect). Where **Variant
Annotation** tells you what is already *known* about a variant (ClinVar clinical significance, by lookup),
Variant Scoring gives a model-*predicted* impact — most valuable exactly where annotation is silent:
**novel / rare / VUS (variants of uncertain significance) and synonymous** coding variants.

## What It Achieves

- Scores each coding variant by CodonFM's masked **ref/alt codon log-likelihood ratio (LLR)** — higher
  LLR ⇒ the model finds the alternate codon less plausible ⇒ more likely disruptive.
- Catches **synonymous** ("silent") variants that rule-based tools dismiss — CodonFM scores at the codon
  level, so a synonymous change that disrupts codon usage still gets a score.
- Writes a ranked results table (by LLR) and logs the run to MLflow for later retrieval.

## How to Use

1. Navigate to **Genomics > Variant Scoring**.
2. Optionally give an **input variants table** (`catalog.schema.table` with columns `chrom, pos, ref, alt`
   and optional `id`). **Leave it blank** to score a built-in demo set (BRAF V600E, EGFR L858R).
3. Optionally set an **output table** (defaults to `<catalog>.<schema>.variant_scoring_results`).
4. Set the MLflow **Experiment** / **Run name** (pre-filled).
5. Click **Run scoring** — a serverless-GPU (H100) job resolves each variant to its CDS codon and scores it.
6. When the run reaches **complete** in *Search Past Runs*, click **View** to see the ranked variants.

### Inputs

| Field | Description | Default |
|-------|-------------|---------|
| Input variants table | Coding variants (`chrom,pos,ref,alt[,id]`) | *(blank → built-in demo)* |
| Output table | Destination Delta table | `<cat>.<sch>.variant_scoring_results` |
| MLflow Experiment | Experiment the run logs to | `gwb_variant_scoring` |
| Run name | Run name for this batch | `variant_scoring_<timestamp>` |

### Outputs

- **Scored variants table** — per variant: gene, transcript, strand, ref→alt codon, `codonfm_llr`
  (+ `ref_ll`/`alt_ll`), ranked by LLR descending.
- **MLflow run** — tagged `feature='variant_scoring'`, metrics `n_variants` / `n_scored`, with the result
  table recorded in the `output_table` tag.

## How It's Implemented

```
coding variant (chrom,pos,ref,alt)
   └─► resolve to CDS codon  (GENCODE transcript table via NVIDIA process_gtf.py
   │                          + reused GRCh38 FASTA + pyfaidx)
   └─► CodonFM Encodon-5B-CDWT  predict_mutation (mask the codon) → ref/alt log-likelihoods → LLR
   └─► ranked results table + MLflow run
```

Coding-variant → CDS-codon resolution follows CodonFM's documented preprocessing (genome FASTA + GENCODE
GTF + `pyfaidx`); the GRCh38 FASTA is reused from the variant-calling reference when present, else staged.
CodonFM-CDWT is the family's best at separating pathogenic from benign **synonymous** ClinVar variants.

### Key Files

- `modules/core/app/backend/app/routers/genomics.py` — `/variant_scoring/{start,search,results}`
- `modules/core/app/backend/app/services/genomics.py` — `start_variant_scoring`, `search_variant_scoring`, `pull_variant_scoring_results`
- `modules/core/app/frontend/src/components/VariantScoringTab.tsx` — the form, search, and ranked results dialog
- `modules/genomics/variant_scoring/variant_scoring_v1` — the batch job (resolver + CodonFM-CDWT scoring)

### Dependencies

- CodonFM Encodon-5B-CDWT weights (staged to the shared `codonfm_weights` Volume; batch model, no serving endpoint)
- GENCODE transcript table + a GRCh38 FASTA (reused from the variant-calling reference, else self-staged)
