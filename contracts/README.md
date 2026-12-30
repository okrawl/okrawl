# OKrawl contracts (X Layer)

| Contract | What it does |
|---|---|
| `CrawlerRegistry` | Start a crawler by paying 1,000,000 OKRAWL. By default the **whole** amount is burned to `0x…dEaD`: nobody can recover it and the contract holds no tokens. Crawler names are unique: 3–20 characters, lowercase letters, digits and hyphens. Owners can stop their crawler at any time (`stop`). The server writes each crawler's ML-DSA-65 key hash once. |
| `RewardDistributor` | Daily OKB rewards for crawler owners. The treasury wallet deposits into the pool, the server posts a Merkle root for each day, and owners claim with a proof. Shares not claimed within 90 days return to the pool. |

## Money flow

```
Xeno trading fee (3% of every trade, paid in OKB)
   ├─ 1% ──► Xeno (launchpad)
   └─ 2% ──► treasury wallet
               ├─ 60%: GPUs, servers, development and team
               └─ 40% ──deposit()──► RewardDistributor ──daily root──► crawler owners claim()
```

- **Split:** the owner makes the 60/40 split from the treasury wallet and deposits the crawlers' share. Xeno pays fees to wallets and fixes the receivers at launch,
  so the fee goes to the treasury wallet rather than straight to a contract.
- **Shares:** each day is split by the unique text (tokens) that registered crawlers added to the dataset. Team
  crawlers earn nothing.
- **Turns:** all crawlers use the server's browsers in turns, so every crawler gets the same number of page opens.
  Earnings depend on how many of those pages are kept.

## Security design

- **Owner:** the treasury wallet, a regular wallet kept separate from the server wallet; its key never goes on the
  server, and a hardware wallet is recommended. Ownership moves in two steps: a transfer is started, and the new owner accepts with
  `acceptOwnership()`.
- **Server key (operator):** can do only two things: write key hashes and post daily epochs. An epoch cannot exceed
  the `maxPerEpoch` cap or the money in the pool. If the key is stolen, the loss is at most one day's cap. The owner can
  replace the server address at any time.
- **Wrong epoch:** the owner can cancel an epoch within 24 hours of posting, if nobody has claimed from it.
- **Reserved money:** the owner cannot touch money reserved for an epoch; it can withdraw only the unallocated balance.
- **Fee-on-transfer tokens:** a token that takes a fee on transfer cannot under-burn the crawler price; the contract
  measures what actually arrived and was burned.
- **Stake (optional model):** at deployment, `BURN_BPS` and `EXIT_DAYS` can set a hybrid model: part is burned, the
  rest is a stake returned after a waiting period once the crawler is stopped. The owner has no function that can touch
  stakes; a test checks the full list of state-changing functions. The default is a pure burn.
- **Proof format:** Merkle proofs match OpenZeppelin's `StandardMerkleTree` exactly. The Python tool and the official
  JS library are compared in the tests.

## Post-quantum (ML-DSA-65)

- **Keys:** each crawler has an ML-DSA-65 key on the server, and the key's hash is written to `CrawlerRegistry`.
- **Signing:** in each day's reward file, the crawler's contribution is signed with that key. The signed message is
  `keccak256(abi.encode("OKRAWL_CONTRIBUTION_V2", chainId, registry, day, crawlerId, tokens, docs, datasetRoot))`.
  Chain and registry stop a signature from being replayed on another network or deployment. The public key and
  signature are in the same file, so anyone can verify them.
- **On-chain verification:** `ContributionVerifier` checks each signature with X Layer's native ML-DSA-65 precompile
  (`0x786C617965720000000000000000000000000100`, input `pk || sig || message`, output 1 = valid). `attest` accepts a
  contribution only if the key matches the hash in `CrawlerRegistry`, the day is posted in `RewardDistributor` with the
  same dataset root, and the precompile accepts the signature. It stores the result and emits `ContributionVerified`.
  Anyone may call it (the signature is the authorisation); each day and crawler can be verified once. It has no owner
  and holds no funds. The server calls it right after posting the day (`python -m crawler chain daily`, or
  `chain attest --day …`). One verification costs about 235,000 gas, mostly for the 5.3 KB of key and signature.
- **What it proves:** the claim was signed by the key registered for that crawler and has not been changed since. The
  keys are held by the OKrawl server, so it does not prove the server counted honestly; the dataset root and public
  data files are what make the counting checkable.

## Tests

```bash
cd contracts && npm ci && npx hardhat test                # 35 contract tests
npx hardhat node                                          # in another terminal: local chain
npx hardhat run scripts/deploy.js --network localhost
cd .. && python -m pytest -q                              # Python tests, including the end-to-end chain flow
```

## Deployment order

### 1. Testnet (try it here first)

1. Create a new wallet for the server; this is the operator key. Get test OKB from the X Layer faucet.
2. Deploy the contracts:
   ```bash
   cd contracts
   DEPLOYER_KEY=0x… OPERATOR=0xSERVER MAX_PER_EPOCH=5 npx hardhat run scripts/deploy.js --network xlayerTestnet
   ```
   Without `TOKEN`, a mock test token is deployed.
3. Write the printed addresses into `/etc/okrawl.env` on the VPS: `OKRAWL_REGISTRY`, `OKRAWL_DISTRIBUTOR`, `OKRAWL_VERIFIER` and
   `XLAYER_RPC=https://testrpc.xlayer.tech/terigon`.

### 2. Mainnet

1. **Treasury wallet:** a regular wallet, separate from the server wallet (a hardware wallet is recommended).
2. **Token:** launch the token on [Xeno](https://xeno.cash): OKB pair, 3% fee, the whole creator fee to the treasury
   wallet (a single receiver keeps the option to change it later), no opening buy, anti-sniper on, launch terms signed.
3. **Contracts:** deploy on mainnet:
   ```bash
   DEPLOYER_KEY=0x… TOKEN=0xTOKEN OWNER=0xTREASURY OPERATOR=0xSERVER MAX_PER_EPOCH=5 \
     npx hardhat run scripts/deploy.js --network xlayer
   ```
4. **Ownership:** call `acceptOwnership()` on both contracts from the treasury wallet.
5. **First crawler:** the team starts the first crawler. This shows whether the token takes a fee on transfer; if it
   does, the contract reverts and no tokens are lost.
6. **Rewards:** the treasury wallet claims its OKB fees on Xeno and deposits 40% of them into `RewardDistributor` with `deposit()`. The server posts the
   previous day's rewards every night at 00:15 UTC.

## Good to know

- **Audit:** the contracts are small, built on OpenZeppelin and tested against attack scenarios, but they have not had
  an independent security audit. Get one before significant value is at stake.
- **Signature library:** `dilithium-py` is a pure-Python ML-DSA implementation. It is correct but not hardened against
  side-channel attacks. Signatures are made only on the server, so the risk is low.
- **Legal:** a token that promises rewards may be regulated depending on the country. Get legal advice before launch.
