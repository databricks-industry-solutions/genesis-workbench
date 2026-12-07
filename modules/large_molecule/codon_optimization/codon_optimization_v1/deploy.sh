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

# CodonFM codon optimization (batch, no endpoint). Reuses the base CodonFM-5B weights staged by the
# `codonfm` submodule (deploy codonfm first) — no staging here. Works directly on a designed protein
# (back-translate -> masked synonymous-decode), so no genome/transcript reference is needed. CodonFM
# source (Apache-2.0) is cloned at runtime; nothing vendored.

echo ""
echo "▶️ [CodonOpt] Validating bundle (target=$TARGET)"
echo ""
databricks bundle validate --target $TARGET $EXTRA_PARAMS

echo ""
echo "▶️ [CodonOpt] Deploying bundle (target=$TARGET) — creates the run/register jobs"
echo ""
databricks bundle deploy --target $TARGET $EXTRA_PARAMS

echo ""
echo "▶️ [CodonOpt] Running registration job (persist the run job id, grant app permissions, register"
echo "    the 'codon_optimization' batch model)."
echo ""
databricks bundle run --target $TARGET codon_optimization_register $EXTRA_PARAMS --no-wait
