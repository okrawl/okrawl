const { expect } = require("chai");
const { ethers } = require("hardhat");
const { time } = require("@nomicfoundation/hardhat-network-helpers");
const { StandardMerkleTree } = require("@openzeppelin/merkle-tree");
const fs = require("fs");
const path = require("path");

const DAY = 86400n;
const oke = (n) => ethers.parseEther(String(n));

// OpenZeppelin's official tree library: the Python tool must produce the same root.
function tree(epoch, rows) {
  return StandardMerkleTree.of(rows.map(([a, amt]) => [a, epoch, amt]), ["address", "uint64", "uint256"]);
}
const proofFor = (t, addr) => {
  for (const [i, v] of t.entries()) if (v[0] === addr) return { amount: v[2], proof: t.getProof(i) };
  throw new Error("no leaf");
};

describe("RewardDistributor", () => {
  let d, owner, poster, alice, bob, carol, today, yesterday;

  beforeEach(async () => {
    [owner, poster, alice, bob, carol] = await ethers.getSigners();
    d = await (await ethers.getContractFactory("RewardDistributor")).deploy(owner, poster, oke(10));
    await owner.sendTransaction({ to: await d.getAddress(), value: oke(20) });
    today = BigInt(await time.latest()) / DAY;
    yesterday = today - 1n;
  });

  async function post(epoch, rows, total) {
    const t = tree(epoch, rows);
    const sum = total ?? rows.reduce((a, [, x]) => a + x, 0n);
    await d.connect(poster).postEpoch(epoch, t.root, ethers.id("dataset-" + epoch), sum);
    return t;
  }

  it("is funded, an epoch is posted, owners claim with proofs", async () => {
    expect(await d.available()).to.equal(oke(20));
    const t = await post(yesterday, [[alice.address, oke(3)], [bob.address, oke(1)]]);
    expect(await d.outstanding()).to.equal(oke(4));
    expect(await d.available()).to.equal(oke(16));

    const a = proofFor(t, alice.address);
    await expect(d.connect(alice).claim(alice.address, yesterday, a.amount, a.proof))
      .to.changeEtherBalances([alice, d], [oke(3), -oke(3)]);
    await expect(d.connect(alice).claim(alice.address, yesterday, a.amount, a.proof))
      .to.be.revertedWithCustomError(d, "AlreadyClaimed");

    // even when someone else calls for bob, the money goes to bob
    const b = proofFor(t, bob.address);
    await expect(d.connect(carol).claim(bob.address, yesterday, b.amount, b.proof))
      .to.changeEtherBalances([bob, carol], [oke(1), 0n]);
    expect(await d.outstanding()).to.equal(0n);
  });

  it("rejects a wrong amount, a wrong account or someone else's proof", async () => {
    const t = await post(yesterday, [[alice.address, oke(3)], [bob.address, oke(1)]]);
    const a = proofFor(t, alice.address);
    await expect(d.claim(alice.address, yesterday, oke(4), a.proof)).to.be.revertedWithCustomError(d, "InvalidProof");
    await expect(d.claim(carol.address, yesterday, a.amount, a.proof)).to.be.revertedWithCustomError(d, "InvalidProof");
    await expect(d.claim(alice.address, yesterday - 1n, a.amount, a.proof)).to.be.revertedWithCustomError(d, "EpochUnknown");
  });

  it("only the poster, only finished days, within the cap and the pool", async () => {
    const t = tree(yesterday, [[alice.address, oke(1)]]);
    await expect(d.connect(alice).postEpoch(yesterday, t.root, ethers.ZeroHash, oke(1))).to.be.revertedWithCustomError(d, "NotPoster");
    await expect(d.connect(poster).postEpoch(today, t.root, ethers.ZeroHash, oke(1))).to.be.revertedWithCustomError(d, "EpochNotFinished");
    await expect(d.connect(poster).postEpoch(yesterday, t.root, ethers.ZeroHash, oke(11))).to.be.revertedWithCustomError(d, "OverCap");
    await expect(d.connect(poster).postEpoch(yesterday, t.root, ethers.ZeroHash, 0)).to.be.revertedWithCustomError(d, "AmountZero");
    await d.connect(poster).postEpoch(yesterday, t.root, ethers.ZeroHash, oke(10));
    await expect(d.connect(poster).postEpoch(yesterday, t.root, ethers.ZeroHash, oke(1))).to.be.revertedWithCustomError(d, "EpochExists");
    await d.connect(poster).postEpoch(yesterday - 1n, t.root, ethers.ZeroHash, oke(10));
    // the pool is empty now
    await expect(d.connect(poster).postEpoch(yesterday - 2n, t.root, ethers.ZeroHash, oke(1))).to.be.revertedWithCustomError(d, "InsufficientPool");
  });

  it("a compromised poster cannot pay out more than the epoch total", async () => {
    // the tree holds 9 OKB but the epoch was posted with a total of 5
    const t = await post(yesterday, [[alice.address, oke(4)], [bob.address, oke(5)]], oke(5));
    const b = proofFor(t, bob.address);
    await d.claim(bob.address, yesterday, b.amount, b.proof);
    const a = proofFor(t, alice.address);
    await expect(d.claim(alice.address, yesterday, a.amount, a.proof)).to.be.revertedWithCustomError(d, "OverAllocated");
    expect(await d.available()).to.equal(oke(15)); // other epochs' money was not touched
  });

  it("claims several days in one transaction", async () => {
    const t1 = await post(yesterday - 1n, [[alice.address, oke(1)], [bob.address, oke(1)]]);
    const t2 = await post(yesterday, [[alice.address, oke(2)], [carol.address, oke(1)]]);
    const p1 = proofFor(t1, alice.address), p2 = proofFor(t2, alice.address);
    await expect(d.claimMany(alice.address, [
      { epoch: yesterday - 1n, amount: p1.amount, proof: p1.proof },
      { epoch: yesterday, amount: p2.amount, proof: p2.proof },
    ])).to.changeEtherBalance(alice, oke(3));
  });

  it("cancels a wrong epoch within 24 hours if nothing was claimed", async () => {
    const t = await post(yesterday, [[alice.address, oke(2)], [bob.address, oke(1)]]);
    await expect(d.connect(poster).cancelEpoch(yesterday)).to.be.revertedWithCustomError(d, "OwnableUnauthorizedAccount");
    await d.cancelEpoch(yesterday);
    expect(await d.outstanding()).to.equal(0n);
    expect(await d.available()).to.equal(oke(20));
    const a = proofFor(t, alice.address);
    await expect(d.claim(alice.address, yesterday, a.amount, a.proof)).to.be.revertedWithCustomError(d, "EpochClosedErr");

    const t2 = await post(yesterday - 1n, [[alice.address, oke(2)], [bob.address, oke(1)]]);
    const b = proofFor(t2, bob.address);
    await d.claim(bob.address, yesterday - 1n, b.amount, b.proof);
    await expect(d.cancelEpoch(yesterday - 1n)).to.be.revertedWithCustomError(d, "HasClaims");

    await post(yesterday - 2n, [[alice.address, oke(1)], [bob.address, oke(1)]]);
    await time.increase(Number(DAY) + 1);
    await expect(d.cancelEpoch(yesterday - 2n)).to.be.revertedWithCustomError(d, "TooLate");
  });

  it("sweeps unclaimed shares to the treasury after 90 days, not before", async () => {
    const t = await post(yesterday, [[alice.address, oke(2)], [bob.address, oke(1)]]);
    const b = proofFor(t, bob.address);
    await d.claim(bob.address, yesterday, b.amount, b.proof);
    await expect(d.sweep(yesterday, owner.address)).to.be.revertedWithCustomError(d, "TooEarly");
    await time.increase(90 * 86400);
    await expect(d.sweep(yesterday, carol.address)).to.changeEtherBalance(carol, oke(2));
    const a = proofFor(t, alice.address);
    await expect(d.claim(alice.address, yesterday, a.amount, a.proof)).to.be.revertedWithCustomError(d, "EpochClosedErr");
    expect(await d.outstanding()).to.equal(0n);
  });

  it("the owner cannot touch reserved money, only the free balance", async () => {
    await post(yesterday, [[alice.address, oke(6)], [bob.address, oke(4)]]);
    await expect(d.withdrawAvailable(owner.address, oke(11))).to.be.revertedWithCustomError(d, "InsufficientPool");
    await expect(d.withdrawAvailable(carol.address, oke(10))).to.changeEtherBalance(carol, oke(10));
    await expect(d.connect(alice).withdrawAvailable(alice.address, 1)).to.be.revertedWithCustomError(d, "OwnableUnauthorizedAccount");
  });

  it("a claim to a receiver that rejects payment reverts and leaves state intact", async () => {
    const rej = await (await ethers.getContractFactory("RejectingReceiver")).deploy();
    const r = await rej.getAddress();
    const t = await post(yesterday, [[r, oke(1)], [bob.address, oke(1)]]);
    const p = proofFor(t, r);
    await expect(d.claim(r, yesterday, p.amount, p.proof)).to.be.revertedWithCustomError(d, "TransferFailed");
    expect(await d.claimed(yesterday, r)).to.equal(false);
    expect(await d.outstanding()).to.equal(oke(2));
  });

  it("leaf format matches OpenZeppelin StandardMerkleTree exactly", async () => {
    const t = tree(yesterday, [[alice.address, oke(3)]]);
    const leaf = t.leafHash([alice.address, yesterday, oke(3)]);
    expect(await d.leafHash(alice.address, yesterday, oke(3))).to.equal(leaf);
  });

  it("Python's 7-leaf tree gives the same root and proofs as OpenZeppelin", async function () {
    const fx = path.join(__dirname, "fixtures", "python_merkle_multi.json");
    if (!fs.existsSync(fx)) this.skip();
    const data = JSON.parse(fs.readFileSync(fx, "utf8"));
    const oz = StandardMerkleTree.of(data.rows.map(([a, e, amt]) => [a, e, amt]), ["address", "uint64", "uint256"]);
    expect(data.root).to.equal(oz.root);
    for (const [a, e, amt, proof] of data.rows) {
      const i = [...oz.entries()].find(([, v]) => v[0] === a)[0];
      expect(proof).to.deep.equal(oz.getProof(i));
    }
  });

  it("a tree built by the Python tool verifies on chain", async function () {
    const fx = path.join(__dirname, "fixtures", "python_rewards.json");
    if (!fs.existsSync(fx)) this.skip();
    const data = JSON.parse(fs.readFileSync(fx, "utf8"));
    const rows = Object.entries(data.claims).map(([a, c]) => [a, BigInt(data.epoch), BigInt(c.amount)]);
    const ozRoot = StandardMerkleTree.of(rows, ["address", "uint64", "uint256"]).root;
    expect(data.rewards_root).to.equal(ozRoot); // same root
    await owner.sendTransaction({ to: await d.getAddress(), value: BigInt(data.total) });
    await d.setMaxPerEpoch(BigInt(data.total));
    await d.connect(poster).postEpoch(BigInt(data.epoch), data.rewards_root, data.dataset_root, BigInt(data.total));
    for (const [addr, c] of Object.entries(data.claims)) {
      await expect(d.claim(addr, BigInt(data.epoch), BigInt(c.amount), c.proof)).to.changeEtherBalance(addr, BigInt(c.amount));
    }
  });
});
