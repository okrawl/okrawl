// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

import {ERC20} from "@openzeppelin/contracts/token/ERC20/ERC20.sol";

/// @dev For tests only. The real token is launched on Xeno (xeno.cash).
contract MockToken is ERC20 {
    uint256 public feeBps; // for the fee-on-transfer token scenario

    constructor() ERC20("OKrawl Test", "tOKRAWL") {
        _mint(msg.sender, 1_000_000_000 ether);
    }

    function setFeeBps(uint256 bps) external {
        feeBps = bps;
    }

    function _update(address from, address to, uint256 value) internal override {
        if (feeBps > 0 && from != address(0) && to != address(0)) {
            uint256 fee = (value * feeBps) / 10_000;
            super._update(from, address(0xFEE), fee);
            super._update(from, to, value - fee);
        } else {
            super._update(from, to, value);
        }
    }
}

/// @dev A receiver that rejects payment, to test that claim reverts safely.
contract RejectingReceiver {
    receive() external payable {
        revert("no");
    }
}
