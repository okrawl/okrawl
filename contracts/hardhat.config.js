require("@nomicfoundation/hardhat-toolbox");
const path = require("path");
const { subtask } = require("hardhat/config");
const { TASK_COMPILE_SOLIDITY_GET_SOLC_BUILD } = require("hardhat/builtin-tasks/task-names");

// Compiler: the solc package from npm (soljson). No download needed, and the version is pinned.
subtask(TASK_COMPILE_SOLIDITY_GET_SOLC_BUILD, async (args, hre, runSuper) => {
  if (args.solcVersion === "0.8.24") {
    return { compilerPath: path.join(__dirname, "node_modules/solc/soljson.js"), isSolcJs: true,
             version: args.solcVersion, longVersion: require("solc").version() };
  }
  return runSuper();
});

const accounts = process.env.DEPLOYER_KEY ? [process.env.DEPLOYER_KEY] : [];

module.exports = {
  solidity: { version: "0.8.24", settings: { optimizer: { enabled: true, runs: 200 }, evmVersion: "cancun" } },
  paths: { sources: "./src" },
  networks: {
    // X Layer testnet and mainnet. The key is read only from the environment, never written to a file.
    xlayerTestnet: { url: process.env.XLAYER_TESTNET_RPC || "https://testrpc.xlayer.tech", chainId: 1952, accounts },
    xlayer: { url: process.env.XLAYER_RPC || "https://rpc.xlayer.tech", chainId: 196, accounts },
  },
};
