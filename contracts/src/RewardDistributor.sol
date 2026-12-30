// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

import {Ownable, Ownable2Step} from "@openzeppelin/contracts/access/Ownable2Step.sol";
import {ReentrancyGuard} from "@openzeppelin/contracts/utils/ReentrancyGuard.sol";
import {MerkleProof} from "@openzeppelin/contracts/utils/cryptography/MerkleProof.sol";

/// @title OKrawl RewardDistributor
/// @notice Daily OKB rewards for crawler owners.
///
///   1. The project treasury wallet deposits the crawlers' share of trading fee income with `deposit()`.
///   2. The server (poster) posts an epoch for each UTC day: the Merkle root of that day's rewards, the root of the
///      data collected that day and the total paid. An epoch cannot exceed `maxPerEpoch`.
///   3. Each owner claims their share with a Merkle proof whenever they like (`claim`).
///   4. Shares not claimed within 90 days return to the treasury (`sweep`).
///
/// @dev Even if the server key is stolen, at most one epoch's amount (maxPerEpoch) is at risk; the owner can
///      withdraw the pool's unallocated money at any time.
contract RewardDistributor is Ownable2Step, ReentrancyGuard {
    uint64 public constant CLAIM_WINDOW = 90 days;
    uint64 public constant CANCEL_WINDOW = 1 days;

    struct Epoch {
        bytes32 rewardsRoot;  // Merkle root of the rewards (OpenZeppelin MerkleProof format)
        bytes32 datasetRoot;  // root of the data added that day: binds what the payout was for
        uint128 total;
        uint128 claimed;
        uint64 postedAt;
        bool closed;          // cancelled, or expired and swept
    }

    /// @notice Epoch number = UTC day number (block.timestamp / 1 days).
    mapping(uint64 => Epoch) public epochs;
    mapping(uint64 => mapping(address => bool)) public claimed;

    address public poster;
    uint256 public maxPerEpoch;
    /// @notice Total reserved for open epochs but not yet claimed.
    uint256 public outstanding;

    event Deposited(address indexed from, uint256 amount);
    event EpochPosted(uint64 indexed epoch, bytes32 rewardsRoot, bytes32 datasetRoot, uint256 total);
    event Claimed(uint64 indexed epoch, address indexed account, uint256 amount);
    event EpochClosed(uint64 indexed epoch, uint256 returned, address to);
    event PosterChanged(address indexed poster);
    event MaxPerEpochChanged(uint256 maxPerEpoch);
    event Withdrawn(address indexed to, uint256 amount);

    error NotPoster();
    error EpochExists();
    error EpochNotFinished();
    error EpochUnknown();
    error EpochClosedErr();
    error AmountZero();
    error OverCap(uint256 amount, uint256 cap);
    error InsufficientPool(uint256 amount, uint256 available);
    error AlreadyClaimed();
    error InvalidProof();
    error OverAllocated();
    error TooEarly();
    error TooLate();
    error HasClaims();
    error TransferFailed();

    constructor(address owner_, address poster_, uint256 maxPerEpoch_) Ownable(owner_) {
        poster = poster_;
        maxPerEpoch = maxPerEpoch_;
        emit PosterChanged(poster_);
        emit MaxPerEpochChanged(maxPerEpoch_);
    }

    // ---------------------------------------------------------------- funding

    receive() external payable {
        emit Deposited(msg.sender, msg.value);
    }

    function deposit() external payable {
        emit Deposited(msg.sender, msg.value);
    }

    /// @notice Balance not reserved for any epoch, available to distribute.
    function available() public view returns (uint256) {
        return address(this).balance - outstanding;
    }

    // ---------------------------------------------------------------- posting epochs

    function postEpoch(uint64 epoch, bytes32 rewardsRoot, bytes32 datasetRoot, uint256 total) external {
        if (msg.sender != poster) revert NotPoster();
        if (epochs[epoch].postedAt != 0) revert EpochExists();
        if (epoch >= block.timestamp / 1 days) revert EpochNotFinished(); // finished days only
        if (total == 0 || rewardsRoot == bytes32(0)) revert AmountZero();
        if (total > maxPerEpoch) revert OverCap(total, maxPerEpoch);
        uint256 avail = available();
        if (total > avail) revert InsufficientPool(total, avail);

        outstanding += total;
        epochs[epoch] = Epoch({
            rewardsRoot: rewardsRoot,
            datasetRoot: datasetRoot,
            total: uint128(total),
            claimed: 0,
            postedAt: uint64(block.timestamp),
            closed: false
        });
        emit EpochPosted(epoch, rewardsRoot, datasetRoot, total);
    }

    // ---------------------------------------------------------------- claiming

    /// @notice Pays `account` its share for `epoch`. Anyone can call it; the money always goes to `account`
    ///         (so a relayer can pay the gas for the owner).
    function claim(address account, uint64 epoch, uint256 amount, bytes32[] calldata proof) public nonReentrant {
        Epoch storage e = epochs[epoch];
        if (e.postedAt == 0) revert EpochUnknown();
        if (e.closed) revert EpochClosedErr();
        if (claimed[epoch][account]) revert AlreadyClaimed();
        if (amount == 0) revert AmountZero();
        bytes32 leaf = leafHash(account, epoch, amount);
        if (!MerkleProof.verifyCalldata(proof, e.rewardsRoot, leaf)) revert InvalidProof();
        if (uint256(e.claimed) + amount > e.total) revert OverAllocated();

        claimed[epoch][account] = true;
        e.claimed += uint128(amount);
        outstanding -= amount;
        emit Claimed(epoch, account, amount);
        _send(account, amount);
    }

    struct ClaimArgs {
        uint64 epoch;
        uint256 amount;
        bytes32[] proof;
    }

    /// @notice Claims several days in one transaction.
    function claimMany(address account, ClaimArgs[] calldata items) external {
        for (uint256 i; i < items.length; ++i) {
            claim(account, items[i].epoch, items[i].amount, items[i].proof);
        }
    }

    /// @notice The contract and the Python tool build the same leaf: keccak256(keccak256(abi.encode(account, epoch, amount))).
    function leafHash(address account, uint64 epoch, uint256 amount) public pure returns (bytes32) {
        return keccak256(bytes.concat(keccak256(abi.encode(account, epoch, amount))));
    }

    // ---------------------------------------------------------------- safety and admin

    /// @notice Cancels a wrongly posted epoch within 24 hours of posting, if nobody has claimed from it.
    ///         The amount returns to the pool.
    function cancelEpoch(uint64 epoch) external onlyOwner {
        Epoch storage e = epochs[epoch];
        if (e.postedAt == 0) revert EpochUnknown();
        if (e.closed) revert EpochClosedErr();
        if (block.timestamp > e.postedAt + CANCEL_WINDOW) revert TooLate();
        if (e.claimed != 0) revert HasClaims();
        e.closed = true;
        outstanding -= e.total;
        emit EpochClosed(epoch, e.total, address(this));
    }

    /// @notice Sends the unclaimed part of an epoch older than 90 days to `to` (the treasury).
    function sweep(uint64 epoch, address to) external onlyOwner nonReentrant {
        Epoch storage e = epochs[epoch];
        if (e.postedAt == 0) revert EpochUnknown();
        if (e.closed) revert EpochClosedErr();
        if (block.timestamp < e.postedAt + CLAIM_WINDOW) revert TooEarly();
        uint256 rest = uint256(e.total) - e.claimed;
        e.closed = true;
        outstanding -= rest;
        emit EpochClosed(epoch, rest, to);
        _send(to, rest);
    }

    /// @notice Withdraws money not reserved for any epoch (e.g. to stop distribution).
    function withdrawAvailable(address to, uint256 amount) external onlyOwner nonReentrant {
        uint256 avail = available();
        if (amount > avail) revert InsufficientPool(amount, avail);
        emit Withdrawn(to, amount);
        _send(to, amount);
    }

    function setPoster(address poster_) external onlyOwner {
        poster = poster_;
        emit PosterChanged(poster_);
    }

    function setMaxPerEpoch(uint256 maxPerEpoch_) external onlyOwner {
        maxPerEpoch = maxPerEpoch_;
        emit MaxPerEpochChanged(maxPerEpoch_);
    }

    function _send(address to, uint256 amount) private {
        if (amount == 0) return;
        (bool ok,) = payable(to).call{value: amount}("");
        if (!ok) revert TransferFailed();
    }
}
