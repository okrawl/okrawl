// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

/// @notice Test stand-in for X Layer's ML-DSA-65 precompile. Its runtime code is placed at the precompile address
///         with `hardhat_setCode`. It returns 1 only for the one input whose hash is stored in slot 0, 0 for anything
///         else, and no data at all when slot 1 is non-zero (like a node where the precompile is not active).
contract MockMLDSA65 {
    bytes32 private validInputHash; // slot 0
    uint256 private inactive;       // slot 1

    fallback(bytes calldata input) external returns (bytes memory) {
        if (inactive != 0) return "";
        return abi.encode(keccak256(input) == validInputHash ? uint256(1) : uint256(0));
    }
}
