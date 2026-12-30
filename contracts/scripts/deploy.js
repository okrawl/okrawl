// Deploy:  npx hardhat run scripts/deploy.js --network xlayerTestnet
//
// Environment variables:
//   DEPLOYER_KEY     secret key of the deploying wallet (a little OKB for gas only; ownership moves to OWNER at once)
//   TOKEN            the OKRAWL token address from Xeno (xeno.cash). Leave empty locally or on testnet to deploy a mock token.
//   OWNER            owner of the contracts: the treasury wallet (separate from OPERATOR; key never on the server)
//   OPERATOR         the server's address (writes crawler key hashes, posts daily epochs)
//   MAX_PER_EPOCH    most OKB that can be distributed in one day (e.g. 5). Caps the loss if the server key is stolen.
//   SPAWN_COST       tokens paid per crawler (default 1000000)
//   BURN_BPS         how much of it is burned, in basis points (default 10000 = all of it)
//                    For the hybrid model, e.g. BURN_BPS=1000 EXIT_DAYS=7: 10% is burned and 90% becomes a stake.
//   EXIT_DAYS        exit delay in the stake model (unused with a pure burn, default 0)
const { ethers, network } = require("hardhat");
const fs = require("fs");
const path = require("path");

async function main() {
  const [deployer] = await ethers.getSigners();
  const owner = process.env.OWNER || deployer.address;
  const operator = process.env.OPERATOR || deployer.address;
  const spawnCost = ethers.parseEther(process.env.SPAWN_COST || "1000000");
  const maxPerEpoch = ethers.parseEther(process.env.MAX_PER_EPOCH || "5");
  const burnBps = BigInt(process.env.BURN_BPS || "10000");
  const exitDelay = BigInt(process.env.EXIT_DAYS || "0") * 86400n;

  let token = process.env.TOKEN;
  if (!token) {
    if (network.name === "xlayer") throw new Error("TOKEN is required on mainnet");
    const t = await (await ethers.getContractFactory("MockToken")).deploy();
    await t.waitForDeployment();
    token = await t.getAddress();
    console.log("Mock test token:", token);
  }

  // The deployer owns the contracts first, then starts a two-step transfer to OWNER.
  const reg = await (await ethers.getContractFactory("CrawlerRegistry")).deploy(token, spawnCost, burnBps, exitDelay, deployer.address, operator);
  await reg.waitForDeployment();
  const startBlock = (await reg.deploymentTransaction().wait()).blockNumber; // first block the server scans
  const dist = await (await ethers.getContractFactory("RewardDistributor")).deploy(deployer.address, operator, maxPerEpoch);
  await dist.waitForDeployment();
  // No owner, no funds: checks each crawler's daily ML-DSA-65 signature with X Layer's precompile.
  const ver = await (await ethers.getContractFactory("ContributionVerifier")).deploy(await reg.getAddress(), await dist.getAddress());
  await ver.waitForDeployment();

  if (owner.toLowerCase() !== deployer.address.toLowerCase()) {
    await (await reg.transferOwnership(owner)).wait();
    await (await dist.transferOwnership(owner)).wait();
    console.log(`Ownership transfer started. ${owner} must call acceptOwnership() on both contracts.`);
  }

  const out = {
    network: network.name, chainId: Number((await ethers.provider.getNetwork()).chainId),
    token, registry: await reg.getAddress(), distributor: await dist.getAddress(), verifier: await ver.getAddress(), startBlock,
    owner, operator, spawnCost: spawnCost.toString(), burnBps: burnBps.toString(), exitDelay: exitDelay.toString(), maxPerEpoch: maxPerEpoch.toString(),
    deployedAt: new Date().toISOString(),
  };
  const file = path.join(__dirname, "..", "deployments", `${network.name}.json`);
  fs.mkdirSync(path.dirname(file), { recursive: true });
  fs.writeFileSync(file, JSON.stringify(out, null, 2));
  console.log(JSON.stringify(out, null, 2));
}

main().catch((e) => { console.error(e); process.exitCode = 1; });
