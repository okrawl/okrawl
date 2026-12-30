// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

import {IERC20} from "@openzeppelin/contracts/token/ERC20/IERC20.sol";
import {SafeERC20} from "@openzeppelin/contracts/token/ERC20/utils/SafeERC20.sol";
import {Ownable, Ownable2Step} from "@openzeppelin/contracts/access/Ownable2Step.sol";
import {ReentrancyGuard} from "@openzeppelin/contracts/utils/ReentrancyGuard.sol";

/// @title OKrawl CrawlerRegistry
/// @notice Start a crawler by paying tokens.
///
///   - Starting a crawler takes `spawnCost` tokens. `burnBps` of it (e.g. 10%) is burned to 0x…dEaD at once and
///     for good; the rest stays in this contract as the crawler's stake.
///     Deployed with `burnBps = 10000`, the model is a pure burn: everything is burned and there is no stake.
///   - The owner can stop the crawler at any time (`stop`). It stops working and earning at that moment.
///   - The stake is paid back to the owner `exitDelay` (e.g. 14 days) after stopping (`withdraw`).
///
/// @dev There is NO function through which the contract owner can touch stakes. The token address,
///      price, burn rate and exit delay are fixed at deployment and cannot be changed.
contract CrawlerRegistry is Ownable2Step, ReentrancyGuard {
    using SafeERC20 for IERC20;

    address public constant BURN = 0x000000000000000000000000000000000000dEaD;
    uint256 public constant MIN_NAME = 3;
    uint256 public constant MAX_NAME = 20;
    uint256 public constant MAX_BURN_BPS = 10_000; // 100% = pure burn (no stake, no refund)
    uint256 public constant MAX_EXIT_DELAY = 90 days;

    IERC20 public immutable token;
    uint256 public immutable spawnCost;
    uint256 public immutable burnBps;
    uint64 public immutable exitDelay;

    struct Crawler {
        address owner;
        uint64 spawnedAt;
        uint64 unlockAt;      // 0 = running; otherwise stopped, and the stake unlocks at this time
        uint128 stake;        // refundable stake (0 once withdrawn)
        bytes32 pqKeyHash;    // keccak256 of the crawler's ML-DSA-65 public key (written once)
        string name;
    }

    /// @notice Crawler ids start at 1.
    mapping(uint256 => Crawler) private _crawlers;
    uint256 public crawlerCount;
    uint256 public activeCount;
    uint256 public totalStaked;
    /// @dev A name stays reserved even after the crawler stops, so nobody can impersonate it.
    mapping(bytes32 => uint256) public idByNameHash;

    address public operator;
    bool public spawningPaused;

    event CrawlerSpawned(uint256 indexed id, address indexed owner, string name, uint256 burned, uint256 staked);
    event CrawlerStopped(uint256 indexed id, address indexed owner, uint64 unlockAt);
    event StakeWithdrawn(uint256 indexed id, address indexed owner, uint256 amount);
    event CrawlerKeySet(uint256 indexed id, bytes32 pqKeyHash);
    event OperatorChanged(address indexed operator);
    event SpawningPaused(bool paused);

    error InvalidName();
    error NameTaken();
    error Paused();
    error TransferShortfall(uint256 received, uint256 required);
    error NotOperator();
    error NotCrawlerOwner();
    error UnknownCrawler();
    error AlreadyStopped();
    error NotStopped();
    error StillLocked(uint64 unlockAt);
    error NothingToWithdraw();
    error KeyAlreadySet();
    error BadConfig();

    constructor(
        IERC20 token_,
        uint256 spawnCost_,
        uint256 burnBps_,
        uint64 exitDelay_,
        address owner_,
        address operator_
    ) Ownable(owner_) {
        if (address(token_) == address(0) || spawnCost_ == 0) revert BadConfig();
        if (burnBps_ > MAX_BURN_BPS || exitDelay_ > MAX_EXIT_DELAY) revert BadConfig();
        if (spawnCost_ - (spawnCost_ * burnBps_) / 10_000 > type(uint128).max) revert BadConfig();
        token = token_;
        spawnCost = spawnCost_;
        burnBps = burnBps_;
        exitDelay = exitDelay_;
        operator = operator_;
        emit OperatorChanged(operator_);
    }

    // ---------------------------------------------------------------- starting

    /// @notice Takes `spawnCost` tokens, burns `burnBps` of them and starts a new crawler named `name`.
    /// @dev Requires `approve(registry, spawnCost)` on the token first.
    function spawn(string calldata name) external nonReentrant returns (uint256 id) {
        if (spawningPaused) revert Paused();
        bytes32 nameHash = _checkName(name);
        if (idByNameHash[nameHash] != 0) revert NameTaken();

        // Measure what actually arrived, so a fee-on-transfer token cannot under-pay.
        uint256 before = token.balanceOf(address(this));
        token.safeTransferFrom(msg.sender, address(this), spawnCost);
        uint256 received = token.balanceOf(address(this)) - before;
        if (received != spawnCost) revert TransferShortfall(received, spawnCost);

        uint256 burned = (spawnCost * burnBps) / 10_000;
        uint256 staked = spawnCost - burned;
        if (burned > 0) {
            uint256 deadBefore = token.balanceOf(BURN);
            token.safeTransfer(BURN, burned);
            uint256 deadGot = token.balanceOf(BURN) - deadBefore;
            if (deadGot != burned) revert TransferShortfall(deadGot, burned);
        }

        id = ++crawlerCount;
        idByNameHash[nameHash] = id;
        _crawlers[id] = Crawler({
            owner: msg.sender,
            spawnedAt: uint64(block.timestamp),
            unlockAt: 0,
            stake: uint128(staked),
            pqKeyHash: bytes32(0),
            name: name
        });
        activeCount += 1;
        totalStaked += staked;
        emit CrawlerSpawned(id, msg.sender, name, burned, staked);
    }

    // ---------------------------------------------------------------- stopping and withdrawing the stake

    /// @notice Stops the crawler. It stops working and earning at once; the stake unlocks after `exitDelay`.
    function stop(uint256 id) external {
        Crawler storage c = _get(id);
        if (msg.sender != c.owner) revert NotCrawlerOwner();
        if (c.unlockAt != 0) revert AlreadyStopped();
        uint64 unlockAt = uint64(block.timestamp) + exitDelay;
        c.unlockAt = unlockAt;
        activeCount -= 1;
        emit CrawlerStopped(id, c.owner, unlockAt);
    }

    /// @notice Pays an unlocked stake back to its owner.
    function withdraw(uint256 id) external nonReentrant {
        Crawler storage c = _get(id);
        if (msg.sender != c.owner) revert NotCrawlerOwner();
        if (c.unlockAt == 0) revert NotStopped();
        if (block.timestamp < c.unlockAt) revert StillLocked(c.unlockAt);
        uint256 amount = c.stake;
        if (amount == 0) revert NothingToWithdraw();
        c.stake = 0;
        totalStaked -= amount;
        emit StakeWithdrawn(id, msg.sender, amount);
        token.safeTransfer(msg.sender, amount);
    }

    // ---------------------------------------------------------------- views

    function crawler(uint256 id) external view returns (Crawler memory) {
        return _get(id);
    }

    function isActive(uint256 id) external view returns (bool) {
        return _get(id).unlockAt == 0;
    }

    function isNameAvailable(string calldata name) external view returns (bool) {
        bytes memory b = bytes(name);
        if (!_validName(b)) return false;
        return idByNameHash[keccak256(b)] == 0;
    }

    // ---------------------------------------------------------------- post-quantum key

    /// @notice The server records the hash of the crawler's ML-DSA-65 key once, after creating it.
    function setCrawlerKey(uint256 id, bytes32 pqKeyHash) external {
        if (msg.sender != operator) revert NotOperator();
        Crawler storage c = _get(id);
        if (pqKeyHash == bytes32(0)) revert BadConfig();
        if (c.pqKeyHash != bytes32(0)) revert KeyAlreadySet();
        c.pqKeyHash = pqKeyHash;
        emit CrawlerKeySet(id, pqKeyHash);
    }

    // ---------------------------------------------------------------- admin (cannot touch stakes)

    function setOperator(address operator_) external onlyOwner {
        operator = operator_;
        emit OperatorChanged(operator_);
    }

    /// @notice Pauses new crawlers in an emergency. Does not affect existing crawlers, stopping or withdrawals.
    function setSpawningPaused(bool paused_) external onlyOwner {
        spawningPaused = paused_;
        emit SpawningPaused(paused_);
    }

    // ---------------------------------------------------------------- internal

    function _get(uint256 id) private view returns (Crawler storage c) {
        if (id == 0 || id > crawlerCount) revert UnknownCrawler();
        return _crawlers[id];
    }

    function _checkName(string calldata name) private pure returns (bytes32) {
        bytes memory b = bytes(name);
        if (!_validName(b)) revert InvalidName();
        return keccak256(b);
    }

    /// @dev 3-20 characters: lowercase a-z, digits 0-9 and hyphens; no leading, trailing or double hyphen.
    function _validName(bytes memory b) private pure returns (bool) {
        uint256 n = b.length;
        if (n < MIN_NAME || n > MAX_NAME) return false;
        if (b[0] == "-" || b[n - 1] == "-") return false;
        for (uint256 i; i < n; ++i) {
            bytes1 ch = b[i];
            bool ok = (ch >= "a" && ch <= "z") || (ch >= "0" && ch <= "9") || ch == "-";
            if (!ok) return false;
            if (ch == "-" && b[i - 1] == "-") return false;
        }
        return true;
    }
}
