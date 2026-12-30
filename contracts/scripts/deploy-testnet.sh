#!/usr/bin/env bash
# Deploys CrawlerRegistry, RewardDistributor and ContributionVerifier (plus a mock token) to X Layer testnet.
# Run it yourself in a terminal:  bash contracts/scripts/deploy-testnet.sh
#
# It asks for the server wallet's secret key without showing it. The key is kept only in this process's memory:
# it is not printed, not written to any file and not saved in shell history.
# On testnet the server wallet deploys and owns the contracts; on mainnet the treasury wallet will own them.
set -euo pipefail
cd "$(dirname "$0")/.."

OPERATOR=0x4Aa53e51aadF05331d7aCE0B0F54B9A3D18aF09c   # server wallet (public address)

if [ ! -d node_modules ]; then
  echo "Installing contract tools (one time)..."
  npm ci --no-audit --no-fund >/dev/null
fi

echo "X Layer TESTNET deployment. Server wallet: $OPERATOR"
read -r -s -p "Paste the server wallet's secret key and press Enter (it will not be shown): " DEPLOYER_KEY
echo
case "$DEPLOYER_KEY" in
  0x*) ;;
  *) DEPLOYER_KEY="0x$DEPLOYER_KEY" ;;
esac
if [ ${#DEPLOYER_KEY} -ne 66 ]; then
  echo "That does not look like a secret key (expected 64 hex characters). Nothing was deployed."
  exit 1
fi

DEPLOYER_KEY="$DEPLOYER_KEY" OPERATOR="$OPERATOR" MAX_PER_EPOCH=5 \
  npx hardhat run scripts/deploy.js --network xlayerTestnet 2>&1 | grep -v "^WARNING: You are currently using Node.js"
unset DEPLOYER_KEY

echo
echo "Done. The addresses are saved in contracts/deployments/xlayerTestnet.json"
