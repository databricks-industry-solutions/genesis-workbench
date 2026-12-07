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

# CodonFM (Encodon-5B) is registered as a BATCH model (no serving endpoint — all genomics is batch).
# Mirrors OpenFold3: the weights (~19 GB, nvidia/CodonFM-Encodon-5B-v1, NVIDIA Open Model License, PUBLIC)
# are staged ONCE to the model Volume at deploy; batch jobs restore from the Volume. CodonFM source
# (Apache-2.0) is cloned/pip-installed by the jobs at runtime. Nothing vendored, no token/secret needed.

echo ""
echo "▶️ [CodonFM] Validating bundle (target=$TARGET)"
echo ""
databricks bundle validate --target $TARGET $EXTRA_PARAMS

echo ""
echo "▶️ [CodonFM] Deploying bundle (target=$TARGET) — creates the model Volume + the run/register jobs"
echo ""
databricks bundle deploy --target $TARGET $EXTRA_PARAMS

echo ""
echo "▶️ [CodonFM] Running registration job (stage the ~19 GB weights to the Volume, persist the run job"
echo "    id, grant app permissions, register the 'codonfm' batch model)."
echo ""
databricks bundle run --target $TARGET codonfm_register $EXTRA_PARAMS --no-wait
