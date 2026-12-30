const { expect } = require("chai");
const { ethers, network } = require("hardhat");
const { time } = require("@nomicfoundation/hardhat-network-helpers");

const PRECOMPILE = "0x786c617965720000000000000000000000000100";
const COST = ethers.parseEther("1000000");
const coder = ethers.AbiCoder.defaultAbiCoder();

// A local chain has no post-quantum precompile. MockMLDSA65's code is placed at the precompile address; it accepts
// exactly one input (hash in slot 0) and returns no data when slot 1 is set. Real ML-DSA-65 verification by X Layer
// is tested in tests/test_chain.py::test_xlayer_precompile_live.
async function installPrecompile() {
  const art = await artifacts.readArtifact("MockMLDSA65");
  await network.provider.send("hardhat_setCode", [PRECOMPILE, art.deployedBytecode]);
}
async function acceptOnly(input) {
  await network.provider.send("hardhat_setStorageAt", [PRECOMPILE, "0x0", ethers.keccak256(input)]);
}
async function setInactive(on) {
  await network.provider.send("hardhat_setStorageAt", [PRECOMPILE, "0x1", ethers.toBeHex(on ? 1 : 0, 32)]);
}

describe("ContributionVerifier (ML-DSA-65 via X Layer precompile)", () => {
  let token, reg, dist, ver, owner, op, alice;
  let epoch, datasetRoot, pk, sig;
  const TOKENS = 123456n, DOCS = 42n;

  beforeEach(async () => {
    [owner, op, alice] = await ethers.getSigners();
    token = await (await ethers.getContractFactory("MockToken")).deploy();
    reg = await (await ethers.getContractFactory("CrawlerRegistry")).deploy(token, COST, 10000n, 0n, owner, op);
    dist = await (await ethers.getContractFactory("RewardDistributor")).deploy(owner, op, ethers.parseEther("5"));
    ver = await (await ethers.getContractFactory("ContributionVerifier")).deploy(reg, dist);
    await installPrecompile();
    await setInactive(false);

    await token.transfer(alice, COST);
    await token.connect(alice).approve(reg, COST);
    await reg.connect(alice).spawn("alice-bot");
    pk = ethers.randomBytes(1952);
    sig = ethers.randomBytes(3309);
    await reg.connect(op).setCrawlerKey(1, ethers.keccak256(pk));

    epoch = BigInt(Math.floor((await time.latest()) / 86400));
    await time.increase(86400);
    datasetRoot = ethers.hexlify(ethers.randomBytes(32));
    await owner.sendTransaction({ to: await dist.getAddress(), value: ethers.parseEther("1") });
    await dist.connect(op).postEpoch(epoch, ethers.hexlify(ethers.randomBytes(32)), datasetRoot, ethers.parseEther("1"));
  });

  async function message(e = epoch, id = 1n, tokens = TOKENS, docs = DOCS, root = datasetRoot) {
    return ver.contributionMessage(e, id, tokens, docs, root);
  }
  async function acceptSignature() {
    await acceptOnly(ethers.concat([pk, sig, await message()]));
  }

  it("message matches the reference vector shared with Python", async () => {
    // Same inputs as tests/test_chain.py::MESSAGE_VECTOR, built off chain for chain 196 and registry 0x11…11
    const enc = coder.encode(
      ["string", "uint256", "address", "uint64", "uint256", "uint256", "uint256", "bytes32"],
      ["OKRAWL_CONTRIBUTION_V2", 196n, "0x" + "11".repeat(20), 20815n, 7n, 123456n, 42n, "0x" + "ab".repeat(32)]);
    expect(ethers.keccak256(enc)).to.equal("0x217894cfbedcad44d3b271a18c9f0d2b6096648ea5cf5bafe1da8c22e9538de4");
    // and the contract builds it the same way for its own chain and registry
    const chainId = (await ethers.provider.getNetwork()).chainId;
    const mine = coder.encode(
      ["string", "uint256", "address", "uint64", "uint256", "uint256", "uint256", "bytes32"],
      ["OKRAWL_CONTRIBUTION_V2", chainId, await reg.getAddress(), epoch, 1n, TOKENS, DOCS, datasetRoot]);
    expect(await message()).to.equal(ethers.keccak256(mine));
  });

  it("records a valid signature and emits the contribution", async () => {
    await acceptSignature();
    const m = await message();
    await expect(ver.connect(alice).attest(epoch, 1, TOKENS, DOCS, pk, sig))
      .to.emit(ver, "ContributionVerified").withArgs(epoch, 1n, TOKENS, DOCS, datasetRoot, m);
    expect(await ver.verified(epoch, 1)).to.equal(m);
  });

  it("anyone can submit it, but only once per day and crawler", async () => {
    await acceptSignature();
    await ver.connect(alice).attest(epoch, 1, TOKENS, DOCS, pk, sig);
    await expect(ver.attest(epoch, 1, TOKENS, DOCS, pk, sig)).to.be.revertedWithCustomError(ver, "AlreadyVerified");
  });

  it("rejects a signature the precompile does not accept", async () => {
    await acceptSignature();
    const bad = Uint8Array.from(sig);
    bad[100] ^= 1;
    await expect(ver.attest(epoch, 1, TOKENS, DOCS, pk, bad)).to.be.revertedWithCustomError(ver, "InvalidSignature");
  });

  it("rejects inflated numbers: the signature covers tokens and documents", async () => {
    await acceptSignature();
    await expect(ver.attest(epoch, 1, TOKENS * 2n, DOCS, pk, sig)).to.be.revertedWithCustomError(ver, "InvalidSignature");
    await expect(ver.attest(epoch, 1, TOKENS, DOCS + 1n, pk, sig)).to.be.revertedWithCustomError(ver, "InvalidSignature");
  });

  it("rejects a key that is not the crawler's registered key", async () => {
    await acceptSignature();
    await expect(ver.attest(epoch, 1, TOKENS, DOCS, ethers.randomBytes(1952), sig))
      .to.be.revertedWithCustomError(ver, "WrongKey");
  });

  it("rejects a crawler without a key", async () => {
    await token.transfer(alice, COST);
    await token.connect(alice).approve(reg, COST);
    await reg.connect(alice).spawn("no-key-bot");
    await expect(ver.attest(epoch, 2, TOKENS, DOCS, pk, sig)).to.be.revertedWithCustomError(ver, "NoKey");
  });

  it("rejects a day that was not posted, or was cancelled", async () => {
    await expect(ver.attest(epoch + 5n, 1, TOKENS, DOCS, pk, sig)).to.be.revertedWithCustomError(ver, "EpochNotPosted");
    await acceptSignature();
    await dist.cancelEpoch(epoch);
    await expect(ver.attest(epoch, 1, TOKENS, DOCS, pk, sig)).to.be.revertedWithCustomError(ver, "EpochClosed");
  });

  it("treats a missing or inactive precompile as invalid, never as valid", async () => {
    await acceptSignature();
    await setInactive(true); // the precompile returns no data, like a node before the hard fork
    await expect(ver.attest(epoch, 1, TOKENS, DOCS, pk, sig)).to.be.revertedWithCustomError(ver, "InvalidSignature");
    await network.provider.send("hardhat_setCode", [PRECOMPILE, "0x"]); // no code at all
    await expect(ver.attest(epoch, 1, TOKENS, DOCS, pk, sig)).to.be.revertedWithCustomError(ver, "InvalidSignature");
  });

  it("checks lengths before calling the precompile", async () => {
    const m = await message();
    await acceptOnly(ethers.concat([pk, sig, m]));
    expect(await ver.verifyMLDSA65(pk, sig, m)).to.equal(true);
    expect(await ver.verifyMLDSA65(pk.slice(1), sig, m)).to.equal(false);
    expect(await ver.verifyMLDSA65(pk, ethers.concat([sig, "0x00"]), m)).to.equal(false);
  });

  it("cannot be deployed without its contracts", async () => {
    const F = await ethers.getContractFactory("ContributionVerifier");
    await expect(F.deploy(ethers.ZeroAddress, dist)).to.be.revertedWithCustomError(ver, "BadConfig");
  });
});
