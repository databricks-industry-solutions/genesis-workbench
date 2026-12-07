# Variant Scoring (CodonFM)

## Introduction

Variant Scoring ranks **coding** genetic variants by how disruptive they are, using NVIDIA **CodonFM**
(Encodon-5B-**CDWT**, the codon-weighted-masking checkpoint tuned for variant effect). Where **Variant
Annotation** tells you what is already *known* about a variant (ClinVar clinical significance, by lookup),
Variant Scoring gives a model-*predicted* impact — most valuable exactly where annotation is silent:
**novel / rare / VUS (variants of uncertain significance) and synonymous** coding variants.

## What It Achieves

- Scores each coding variant by CodonFM's masked **ref/alt codon log-likelihood ratio (LLR)** — higher
  LLR ⇒ the model finds the alternate codon much less plausible than the reference ⇒ more likely disruptive.
- Catches **synonymous** ("silent") variants that rule-based tools dismiss — CodonFM scores at the codon
  level, so a synonymous change that uses an implausible codon still gets a score.
- Consumes upstream genomics tables directly (see Inputs) and, for whole-exome inputs, pre-filters to coding
  exons and caps the count so it scores the meaningful subset.
- Writes a ranked results table (by LLR) and logs the run to MLflow for later retrieval.

## How to Use

1. Navigate to **Genomics > Variant Scoring**.
2. Provide variants one of three ways:
   - an **input variants table** — either native `chrom, pos, ref, alt` (+ optional `id`), **or** a
     VCF/Glow-ingested table (`contigName, start, referenceAllele, alternateAlleles, …`),
   - **pick a prior run** — a VCF Ingestion run (its ingested table) or a Variant Annotation run (the full
     table it annotated), or
   - **leave it blank** to score a built-in demo set (BRAF V600E, EGFR L858R).
3. Optionally set an **output table** (defaults to `<catalog>.<schema>.variant_scoring_results`) and the
   **max variants** cap (default 5000) for large inputs.
4. Set the MLflow **Experiment** / **Run name** (pre-filled).
5. Click **Run scoring** — a serverless-GPU (H100) job resolves each coding variant to its CDS codon and
   scores it.
6. When the run reaches **complete** in *Search Past Runs*, click **View** to see the ranked variants: a
   ranked-LLR chart (missense vs. synonymous) and a table with gene, codon change, **AA change**, and a
   synonymous flag.

### Inputs

| Field | Description | Default |
|-------|-------------|---------|
| Input variants table | Coding variants — native `chrom,pos,ref,alt[,id]` **or** a Glow/VCF-ingested table | *(blank → built-in demo)* |
| Pick a prior run | Use a VCF Ingestion / Variant Annotation run's table as input | *(optional)* |
| Output table | Destination Delta table | `<cat>.<sch>.variant_scoring_results` |
| Max variants | Cap on coding variants scored (for whole-exome inputs) | `5000` |
| MLflow Experiment | Experiment the run logs to | `gwb_variant_scoring` |
| Run name | Run name for this batch | `variant_scoring_<timestamp>` |

### Outputs

- **Scored variants table** — per variant: `id`, gene, transcript, strand, ref→alt codon, `codonfm_llr`
  (+ `ref_ll`/`alt_ll`), ranked by LLR descending. The result view translates the codons to the **AA change**
  and flags **synonymous** variants.
- **Result view** — stat tiles (variants scored · most disruptive · synonymous flagged · genes) + a
  ranked-LLR bar chart (blue = missense, amber = synonymous) + the ranked table.
- **MLflow run** — tagged `feature='variant_scoring'`, with the result table in the `output_table` tag and
  `input_variants` / `coding_variants` / `scored_capped` tags describing the scale reduction.

## How It's Implemented

```
variants table (native chrom/pos/ref/alt OR Glow: contigName/start/referenceAllele/alternateAlleles)
   └─► normalize the schema (Glow start is 0-based → +1; array alt/names → first element; id → chrom:pos)
   └─► restrict to GENCODE chromosomes, then keep only variants inside a coding EXON (vectorized interval
   │   test), cap at max_variants  — turns a whole-exome (~1M) input into the coding subset
   └─► resolve each to its CDS codon (GENCODE transcript table via NVIDIA process_gtf.py + GRCh38 FASTA + pyfaidx)
   └─► CodonFM Encodon-5B-CDWT  predict_mutation (mask the codon) → ref/alt log-likelihoods → LLR
   └─► ranked results table + MLflow run
```

The input is **schema-normalized** so the "pick a prior run" picker can feed an upstream VCF-ingestion/
annotation table straight in. Because scoring is a per-variant model call meant for coding variants, a
whole-exome table is first reduced to variants inside a coding exon and **capped** (`max_variants`). Coding-
variant → CDS-codon resolution follows CodonFM's documented preprocessing (genome FASTA + GENCODE GTF +
`pyfaidx`); the GRCh38 FASTA is reused from the variant-calling reference when present, else staged.
CodonFM-CDWT is the family's checkpoint tuned to separate disruptive from benign codon substitutions,
including **synonymous** ones.

### Key Files

- `modules/core/app/backend/app/routers/genomics.py` — `/variant_scoring/{start,search,results}` + `/variant_annotation/successful` (picker)
- `modules/core/app/backend/app/services/genomics.py` — `start_variant_scoring`, `search_variant_scoring`, `pull_variant_scoring_results`, `list_successful_variant_annotation`
- `modules/core/app/frontend/src/components/VariantScoringTab.tsx` — form, pick-a-run picker, ranked-LLR chart + table
- `modules/genomics/variant_scoring/variant_scoring_v1` — the batch job (schema normalization + coding-exon prefilter + resolver + CodonFM-CDWT scoring)

### Dependencies

- CodonFM Encodon-5B-CDWT weights (staged to the shared `codonfm_weights` Volume; batch model, no serving endpoint)
- GENCODE transcript table + a GRCh38 FASTA (reused from the variant-calling reference, else self-staged)
