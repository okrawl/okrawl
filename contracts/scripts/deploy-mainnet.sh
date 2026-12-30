#!/usr/bin/env bash
# Deploys CrawlerRegistry, RewardDistributor and ContributionVerifier to X Layer MAINNET for the real OKRAWL token.
# Run it yourself in a terminal, after the token is live on Xeno:
#
#   bash contracts/scripts/deploy-mainnet.sh 0xTOKEN_ADDRESS
#
# The server wallet deploys (it pays a little OKB for gas) and hands ownership to the treasury wallet, which then
# accepts it on okrawl.fun/owner. The script asks for the server wallet's secret key without showing it; the key
# stays only in this process's memory: it is not printed, not written to any file and not saved in shell history.
set -euo pipefail
cd "$(dirname "$0")/.."

TOKEN="${1:-}"
OWNER=0x3b0c71040dE59f8FAde4595ffa4897AE918AaAd1      # treasury wallet (public address)
OPERATOR=0x4Aa53e51aadF05331d7aCE0B0F54B9A3D18aF09c   # server wallet (public address)
RPC="${XLAYER_RPC:-https://rpc.xlayer.tech}"

if ! [[ "$TOKEN" =~ ^0x[0-9a-fA-F]{40}$ ]]; then
  echo "Usage: bash contracts/scripts/deploy-mainnet.sh 0xTOKEN_ADDRESS"
  exit 1
fi
if [ -f deployments/xlayer.json ]; then
  echo "deployments/xlayer.json already exists: the mainnet contracts were deployed before. Nothing was done."
  exit 1
fi

rpc() { curl -s -m 20 -X POST "$RPC" -H 'content-type: application/json' -d "$1"; }
code=$(rpc "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"eth_getCode\",\"params\":[\"$TOKEN\",\"latest\"]}")
if [[ "$code" != *'"result":"0x'?* ]] || [[ "$code" == *'"result":"0x"'* ]]; then
  echo "There is no contract at $TOKEN on X Layer mainnet. Check the address. Nothing was deployed."
  exit 1
fi
# symbol() of the token, decoded from the ABI string
sym=$(rpc "{\"jsonrpc\":\"2.0\",\"id\":2,\"method\":\"eth_call\",\"params\":[{\"to\":\"$TOKEN\",\"data\":\"0x95d89b41\"},\"latest\"]}" |
      python3 -c 'import json,sys
r=json.load(sys.stdin).get("result","0x")[2:]
try:
    n=int(r[64:128],16); print(bytes.fromhex(r[128:128+2*n]).decode())
except Exception: print("?")')

if [ ! -d node_modules ]; then
  echo "Installing contract tools (one time)..."
  npm ci --no-audit --no-fund >/dev/null
fi

echo "X Layer MAINNET deployment"
echo "  Token:     $TOKEN  (symbol: $sym)"
echo "  Owner:     $OWNER  (treasury, accepts ownership afterwards)"
echo "  Operator:  $OPERATOR  (server)"
echo "  Crawler:   1,000,000 tokens, 100% burned. Daily reward cap: 5 OKB."
read -r -p "Type yes to continue: " ok
[ "$ok" = "yes" ] || { echo "Nothing was deployed."; exit 1; }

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

DEPLOYER_KEY="$DEPLOYER_KEY" TOKEN="$TOKEN" OWNER="$OWNER" OPERATOR="$OPERATOR" MAX_PER_EPOCH=5 \
  npx hardhat run scripts/deploy.js --network xlayer 2>&1 | grep -v "^WARNING: You are currently using Node.js"
unset DEPLOYER_KEY

echo
echo "Done. The addresses are saved in contracts/deployments/xlayer.json"
echo "Next: the treasury wallet accepts ownership of both contracts on okrawl.fun/owner"
