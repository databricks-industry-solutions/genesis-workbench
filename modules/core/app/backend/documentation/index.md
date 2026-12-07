# Genesis Workbench Documentation

## Platform

- [AI-Assisted Workflow Generation (Vortex)](ai_assisted_workflows.md) — Visual drag-and-drop canvas for composing and running multi-step pipelines from endpoints, prebuilt workflows, transforms, and data IO; generate a workflow from a plain-language goal with an LLM that self-reviews and repairs its own draft, then track every run with per-node status, JSON view/copy, and one-click Re-run
- [MCP Server](mcp_server.md) — Companion Model Context Protocol server (`mcp-genesis-workbench`) that exposes every deployed endpoint and prebuilt workflow as MCP tools over streamable HTTP, callable from the Databricks AI Playground, Claude, Cursor, or custom agents

## Genomics

- [Variant Calling](variant_calling.md) — GPU-accelerated germline variant calling from FASTQ files using Parabricks
- [GWAS Analysis](gwas_analysis.md) — Genome-wide association testing between genetic variants and phenotypes using Glow
- [VCF Ingestion](vcf_ingestion.md) — Convert VCF files to Delta tables for querying and analysis
- [Variant Annotation](variant_annotation.md) — Annotate variants with ClinVar clinical significance data
- [Variant Scoring](variant_scoring.md) — Rank coding variants by CodonFM (Encodon-5B-CDWT) predicted impact (ref/alt codon log-likelihood ratio); complements ClinVar annotation for novel/VUS/synonymous variants

## Large Molecule

- [Protein Structure Prediction](protein_structure_prediction.md) — Predict 3D protein structures with ESMFold (fast) or OpenFold3 (high-accuracy, complexes)
- [Protein Design](protein_design.md) — Design novel proteins by redesigning specified regions using RFDiffusion + ProteinMPNN
- [Inverse Folding](inverse_folding.md) — Design new sequences for a fixed backbone with ProteinMPNN, each validated by re-folding with ESMFold
- [Sequence Similarity Search](sequence_search.md) — Fast BLAST-like search across 150M+ sequences using ESM-2 embeddings
- [RFD4-Proteina Design](rfd4_proteina_design.md) — Generate novel protein backbones + sequences with the NVIDIA×Baker RFD4-Proteina flow-matching model, served on a GPU_XLARGE (1× H100) endpoint via Express env_pack; de-novo monomer design, first-draft target-conditioned (binder/motif) design, and optional LoRA fine-tuning
- [Antibody Design (VHH)](antibody_design.md) — Generate + reward-optimize single-domain (VHH/nanobody) antibodies against an antigen epitope with RFD4-Proteina (served on an H100 endpoint), scored on binding (Boltz ipTM), fold confidence (ESMFold pLDDT), and developability (solubility, half-life, Tm, low immunogenicity)
- [Vaccine Immunogen Design](vaccine_immunogen.md) — Graft a conserved epitope onto de-novo stable scaffolds with RFD4-Proteina motif-scaffolding (served on an H100 endpoint); reward-optimized on epitope-presentation fidelity (motif RMSD), scaffold fold confidence (ESMFold pLDDT), and manufacturability (solubility, Tm, sequence liabilities)
- [Codon Optimization](codon_optimization.md) — Back-translate a protein to a codon-optimized DNA coding sequence with CodonFM (Encodon-5B); swaps synonymous codons to raise the model's masked pseudo-log-likelihood (expressibility) blended with the target host's codon usage (host weight λ; also reports CAI) while preserving the protein exactly — pick a prior Antibody/Enzyme design run to optimize its sequences; bridges protein design to a make-able gene

## Small Molecule

- [Guided Molecule Design](guided_molecule_design.md) — Closed-loop small-molecule generator: GenMol grows a seed scaffold/binding motif into novel candidates, scored under hard constraints (Min QED, Max ClinTox) with optional ESMFold+DiffDock binding in the reward, reseeding from the best each iteration
- [Molecular Docking](molecular_docking.md) — Predict protein-ligand binding poses using DiffDock
- [Protein Binder Design](protein_binder_design.md) — Design proteins that bind a target protein using Proteina-Complexa
- [Ligand Binder Design](ligand_binder_design.md) — Design proteins that bind a small molecule using Proteina-Complexa-Ligand
- [Motif Scaffolding](motif_scaffolding.md) — Transplant functional motifs into new protein scaffolds
- [Guided Enzyme Optimization](enzyme_optimization.md) — Reward-weighted optimization loop on top of motif scaffolding; scores each candidate on motif fidelity, fold confidence, optional substrate complex, and four developability axes (solubility, anchor-relative half-life, melting temperature, immunogenic burden). Two generation modes: **Fast** (default, ~30 min, no GPU cost — endpoint-based AME with parent resampling between iterations) and **Accurate** (~30-60 min, ~$22 GPU — in-process AME with Feynman-Kac steering biasing diffusion toward developability)
- [ADMET & Safety](admet_safety.md) — Profile molecules for drug-like properties and toxicity using ChemProp (with optional KERMT side-by-side)

## Single Cell

- [Single Cell Analysis](single_cell_analysis.md) — End-to-end scRNA-seq processing with Scanpy or RAPIDS, plus interactive results viewer with differential expression, pathway enrichment, and trajectory analysis
- [Cell Type Annotation](cell_type_annotation.md) — Predict cell types per cluster using SCimilarity's 23M-cell reference database
- [Cell Similarity Search](cell_similarity.md) — Find matching cells across published studies using SCimilarity embeddings
- [Gene Perturbation Prediction](perturbation_prediction.md) — Predict effects of gene knockouts or overexpression using scGPT

## NVIDIA BioNeMo

- [ESM2 Fine-tuning & Inference](bionemo_esm2.md) — Fine-tune and run inference with NVIDIA's ESM-2 protein language model
- [KERMT (ADMET fine-tune)](kermt_admet.md) — Fine-tune NVIDIA-BioNeMo KERMT (Kinetic GROVER Multi-Task GNN) on a SMILES+target assay, deploy it as a serving endpoint, and compare its toxicity/ADMET predictions side-by-side with ChemProp in the Small Molecule ADMET tab
