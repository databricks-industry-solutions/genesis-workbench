#!/bin/bash
set -e

CLOUD=$1
EXTRA_PARAMS=${@:2}

case "$CLOUD" in
  aws)   TARGET=prod_aws ;;
  azure) TARGET=prod_azure ;;
  gcp)   TARGET=prod_gcp ;;
  *) echo "Usage: $0 <aws|azure|gcp> --var=..."; exit 1 ;;
esac

# CodonFM variant scoring (batch, no endpoint). Reuses the GRCh38 FASTA already staged for variant calling
# (gwas_reference) and the CodonFM weights Volume (codonfm). The register job stages the CDWT checkpoint +
# the GENCODE transcript table, then registers the 'variant_scoring' batch model. Depends on the `codonfm`
# submodule's Volume existing (deploy codonfm first). Nothing vendored; CodonFM source cloned at runtime.

echo ""
echo "▶️ [VariantScoring] Validating bundle (target=$TARGET)"
echo ""
databricks bundle validate --target $TARGET $EXTRA_PARAMS

echo ""
echo "▶️ [VariantScoring] Deploying bundle (target=$TARGET) — creates the reference Volume + the run/register jobs"
echo ""
databricks bundle deploy --target $TARGET $EXTRA_PARAMS

echo ""
echo "▶️ [VariantScoring] Running registration job (stage CDWT + GENCODE table, grant permissions,"
echo "    register the 'variant_scoring' batch model)."
echo ""
databricks bundle run --target $TARGET variant_scoring_register $EXTRA_PARAMS --no-wait
