const { expect } = require("chai");
const { ethers } = require("hardhat");
const { time } = require("@nomicfoundation/hardhat-network-helpers");

const COST = ethers.parseEther("1000000"); // 1M tokens = 0.1% of supply
const BURN_BPS = 1000n;                      // 10% is burned
const BURNED = (COST * BURN_BPS) / 10000n;   // 100,000
const STAKE = COST - BURNED;                 // 900,000 stake
const DELAY = 7 * 86400;                     // 7 days
const DEAD = "0x000000000000000000000000000000000000dEaD";

describe("CrawlerRegistry (stake + 10% burn + 7-day exit)", () => {
  let token, reg, owner, op, alice, bob;

  beforeEach(async () => {
    [owner, op, alice, bob] = await ethers.getSigners();
    token = await (await ethers.getContractFactory("MockToken")).deploy();
    reg = await (await ethers.getContractFactory("CrawlerRegistry")).deploy(token, COST, BURN_BPS, DELAY, owner, op);
    await token.transfer(alice, COST * 5n);
    await token.transfer(bob, COST);
  });

  async function spawn(who, name) {
    await token.connect(who).approve(reg, COST);
    return reg.connect(who).spawn(name);
  }

  it("takes 1M: 10% is burned, 90% stays as stake", async () => {
    await expect(spawn(alice, "satoshi-bot"))
      .to.emit(reg, "CrawlerSpawned").withArgs(1n, alice.address, "satoshi-bot", BURNED, STAKE);
    expect(await token.balanceOf(DEAD)).to.equal(BURNED);
    expect(await token.balanceOf(reg)).to.equal(STAKE);
    expect(await token.balanceOf(alice)).to.equal(COST * 4n);
    const c = await reg.crawler(1);
    expect(c.owner).to.equal(alice.address);
    expect(c.stake).to.equal(STAKE);
    expect(c.unlockAt).to.equal(0n);
    expect(await reg.isActive(1)).to.equal(true);
    expect(await reg.activeCount()).to.equal(1n);
    expect(await reg.totalStaked()).to.equal(STAKE);
  });

  it("stop: the crawler goes inactive at once, the stake stays locked for 7 days", async () => {
    await spawn(alice, "exitbot");
    await expect(reg.connect(bob).stop(1)).to.be.revertedWithCustomError(reg, "NotCrawlerOwner");
    await expect(reg.connect(alice).withdraw(1)).to.be.revertedWithCustomError(reg, "NotStopped");

    const tx = await reg.connect(alice).stop(1);
    const unlockAt = BigInt(await time.latest()) + BigInt(DELAY);
    await expect(tx).to.emit(reg, "CrawlerStopped").withArgs(1n, alice.address, unlockAt);
    expect(await reg.isActive(1)).to.equal(false);
    expect(await reg.activeCount()).to.equal(0n);
    await expect(reg.connect(alice).stop(1)).to.be.revertedWithCustomError(reg, "AlreadyStopped");

    await expect(reg.connect(alice).withdraw(1)).to.be.revertedWithCustomError(reg, "StillLocked");
    await time.increase(DELAY - 10);
    await expect(reg.connect(alice).withdraw(1)).to.be.revertedWithCustomError(reg, "StillLocked");
    await time.increase(10);
    await expect(reg.connect(bob).withdraw(1)).to.be.revertedWithCustomError(reg, "NotCrawlerOwner");
    await expect(reg.connect(alice).withdraw(1)).to.emit(reg, "StakeWithdrawn").withArgs(1n, alice.address, STAKE);
    expect(await token.balanceOf(alice)).to.equal(COST * 4n + STAKE); // the burned 10% does not come back
    expect(await reg.totalStaked()).to.equal(0n);
    await expect(reg.connect(alice).withdraw(1)).to.be.revertedWithCustomError(reg, "NothingToWithdraw");
  });

  it("a name stays reserved after stopping (cannot be impersonated)", async () => {
    await spawn(alice, "vitalik");
    await reg.connect(alice).stop(1);
    expect(await reg.isNameAvailable("vitalik")).to.equal(false);
    await token.connect(bob).approve(reg, COST);
    await expect(reg.connect(bob).spawn("vitalik")).to.be.revertedWithCustomError(reg, "NameTaken");
  });

  it("the owner cannot touch stakes in any way", async () => {
    await spawn(alice, "safebot");
    const fns = reg.interface.fragments.filter((f) => f.type === "function" && f.stateMutability !== "view" && f.stateMutability !== "pure").map((f) => f.name).sort();
    // full list of state-changing functions: no admin function can move tokens
    expect(fns).to.deep.equal(["acceptOwnership", "renounceOwnership", "setCrawlerKey", "setOperator", "setSpawningPaused", "spawn", "stop", "transferOwnership", "withdraw"]);
    await reg.setSpawningPaused(true);
    // pausing does not block exits
    await reg.connect(alice).stop(1);
    await time.increase(DELAY);
    await reg.connect(alice).withdraw(1);
    expect(await token.balanceOf(reg)).to.equal(0n);
  });

  it("does not start without approval or with too little balance", async () => {
    await expect(reg.connect(alice).spawn("noapprove")).to.be.reverted;
    const [, , , , poor] = await ethers.getSigners();
    await token.connect(poor).approve(reg, COST);
    await expect(reg.connect(poor).spawn("poorbot")).to.be.reverted;
    expect(await reg.crawlerCount()).to.equal(0n);
  });

  it("name rules", async () => {
    await token.connect(alice).approve(reg, COST * 5n);
    for (const bad of ["ab", "a".repeat(21), "Satoshi", "-bot", "bot-", "a--b", "bot_1", "bot 1", "café", "", "ok.x"]) {
      await expect(reg.connect(alice).spawn(bad), bad).to.be.revertedWithCustomError(reg, "InvalidName");
      expect(await reg.isNameAvailable(bad)).to.equal(false);
    }
    for (const good of ["abc", "a".repeat(20), "okrawl-01", "x-l-r"]) {
      expect(await reg.isNameAvailable(good)).to.equal(true);
    }
  });

  it("a fee-on-transfer token cannot under-pay the stake", async () => {
    await token.setFeeBps(100);
    await token.connect(alice).approve(reg, COST);
    await expect(reg.connect(alice).spawn("feebot")).to.be.revertedWithCustomError(reg, "TransferShortfall");
  });

  it("only the owner can pause, and pausing stops only new crawlers", async () => {
    await expect(reg.connect(alice).setSpawningPaused(true)).to.be.revertedWithCustomError(reg, "OwnableUnauthorizedAccount");
    await reg.setSpawningPaused(true);
    await token.connect(alice).approve(reg, COST);
    await expect(reg.connect(alice).spawn("paused")).to.be.revertedWithCustomError(reg, "Paused");
    await reg.setSpawningPaused(false);
    await reg.connect(alice).spawn("resumed");
  });

  it("the ML-DSA key hash is written only by the operator, and only once", async () => {
    await spawn(alice, "pqbot");
    const h = ethers.keccak256(ethers.toUtf8Bytes("ml-dsa-65 public key bytes"));
    await expect(reg.connect(alice).setCrawlerKey(1, h)).to.be.revertedWithCustomError(reg, "NotOperator");
    await expect(reg.connect(op).setCrawlerKey(2, h)).to.be.revertedWithCustomError(reg, "UnknownCrawler");
    await expect(reg.connect(op).setCrawlerKey(1, ethers.ZeroHash)).to.be.revertedWithCustomError(reg, "BadConfig");
    await expect(reg.connect(op).setCrawlerKey(1, h)).to.emit(reg, "CrawlerKeySet").withArgs(1n, h);
    await expect(reg.connect(op).setCrawlerKey(1, h)).to.be.revertedWithCustomError(reg, "KeyAlreadySet");
  });

  it("pure burn setting (100%): everything is burned, no stake to withdraw", async () => {
    const pure = await (await ethers.getContractFactory("CrawlerRegistry")).deploy(token, COST, 10000, 0, owner, op);
    await token.connect(alice).approve(pure, COST);
    await expect(pure.connect(alice).spawn("burnonly")).to.emit(pure, "CrawlerSpawned").withArgs(1n, alice.address, "burnonly", COST, 0n);
    expect(await token.balanceOf(pure)).to.equal(0n);
    await pure.connect(alice).stop(1);
    await expect(pure.connect(alice).withdraw(1)).to.be.revertedWithCustomError(pure, "NothingToWithdraw");
  });

  it("deployment limits: burn at most 100%, delay at most 90 days", async () => {
    const F = await ethers.getContractFactory("CrawlerRegistry");
    await expect(F.deploy(token, COST, 10001, DELAY, owner, op)).to.be.revertedWithCustomError(reg, "BadConfig");
    await expect(F.deploy(token, COST, 1000, 91 * 86400, owner, op)).to.be.revertedWithCustomError(reg, "BadConfig");
    await expect(F.deploy(token, 0, 1000, DELAY, owner, op)).to.be.revertedWithCustomError(reg, "BadConfig");
    // 0% burn and 0 delay are also valid (pure stake)
    await F.deploy(token, COST, 0, 0, owner, op);
  });

  it("ownership moves in two steps (handover to the treasury wallet)", async () => {
    await reg.transferOwnership(bob);
    expect(await reg.owner()).to.equal(owner.address);
    await reg.connect(bob).acceptOwnership();
    expect(await reg.owner()).to.equal(bob.address);
  });
});
