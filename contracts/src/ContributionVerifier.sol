// SPDX-License-Identifier: MIT
pragma solidity 0.8.24;

interface ICrawlerRegistry {
    struct Crawler {
        address owner;
        uint64 spawnedAt;
        uint64 unlockAt;
        uint128 stake;
        bytes32 pqKeyHash;
        string name;
    }

    function crawler(uint256 id) external view returns (Crawler memory);
}

interface IRewardDistributor {
    function epochs(uint64 epoch)
        external
        view
        returns (bytes32 rewardsRoot, bytes32 datasetRoot, uint128 total, uint128 claimed, uint64 postedAt, bool closed);
}

/// @title OKrawl ContributionVerifier
/// @notice Verifies each crawler's daily ML-DSA-65 signature on chain, with X Layer's native post-quantum precompile.
///
///   Every UTC day the server signs one message per registered crawler: "on day `epoch`, crawler `crawlerId` added
///   `tokens` tokens in `docs` documents to the dataset whose root is `datasetRoot`". `attest` accepts that claim only
///   if all of these hold:
///     - the public key hashes to the key hash recorded for the crawler in CrawlerRegistry;
///     - the day has been posted to RewardDistributor, and `datasetRoot` is the root posted there;
///     - X Layer's ML-DSA-65 precompile says the signature is valid.
///   The result is stored, so anyone can look up which contributions were verified on chain.
///
/// @dev Anyone may call `attest`: the signature is the authorisation, and only the holder of the crawler's key can
///      produce one. Each (day, crawler) can be attested once. The contract holds no funds and has no owner.
contract ContributionVerifier {
    /// @notice X Layer's ML-DSA-65 (FIPS 204) verification precompile.
    ///         Input: pk (1952 bytes) || signature (3309 bytes) || message. Output: 32-byte word, 1 = valid.
    address public constant MLDSA65_PRECOMPILE = 0x786C617965720000000000000000000000000100;
    uint256 public constant PK_LEN = 1952;
    uint256 public constant SIG_LEN = 3309;
    string public constant DOMAIN = "OKRAWL_CONTRIBUTION_V2";

    ICrawlerRegistry public immutable registry;
    IRewardDistributor public immutable distributor;

    /// @notice day => crawler id => the verified message hash (zero if not verified).
    mapping(uint64 => mapping(uint256 => bytes32)) public verified;

    event ContributionVerified(
        uint64 indexed epoch,
        uint256 indexed crawlerId,
        uint256 tokens,
        uint256 docs,
        bytes32 datasetRoot,
        bytes32 message
    );

    error AlreadyVerified();
    error NoKey();
    error WrongKey();
    error EpochNotPosted();
    error EpochClosed();
    error InvalidSignature();
    error BadConfig();

    constructor(ICrawlerRegistry registry_, IRewardDistributor distributor_) {
        if (address(registry_) == address(0) || address(distributor_) == address(0)) revert BadConfig();
        registry = registry_;
        distributor = distributor_;
    }

    /// @notice The 32-byte message the crawler's key signs. Bound to this chain and this registry, so a signature
    ///         cannot be replayed on another network or deployment.
    function contributionMessage(uint64 epoch, uint256 crawlerId, uint256 tokens, uint256 docs, bytes32 datasetRoot)
        public
        view
        returns (bytes32)
    {
        return keccak256(abi.encode(DOMAIN, block.chainid, address(registry), epoch, crawlerId, tokens, docs, datasetRoot));
    }

    /// @notice Verifies and records one crawler's contribution for one day.
    function attest(
        uint64 epoch,
        uint256 crawlerId,
        uint256 tokens,
        uint256 docs,
        bytes calldata publicKey,
        bytes calldata signature
    ) external {
        if (verified[epoch][crawlerId] != bytes32(0)) revert AlreadyVerified();

        bytes32 keyHash = registry.crawler(crawlerId).pqKeyHash;
        if (keyHash == bytes32(0)) revert NoKey();
        if (keccak256(publicKey) != keyHash) revert WrongKey();

        (, bytes32 datasetRoot,,, uint64 postedAt, bool closed) = distributor.epochs(epoch);
        if (postedAt == 0) revert EpochNotPosted();
        if (closed) revert EpochClosed();

        bytes32 message = contributionMessage(epoch, crawlerId, tokens, docs, datasetRoot);
        if (!verifyMLDSA65(publicKey, signature, message)) revert InvalidSignature();

        verified[epoch][crawlerId] = message;
        emit ContributionVerified(epoch, crawlerId, tokens, docs, datasetRoot, message);
    }

    /// @notice Checks an ML-DSA-65 signature over a 32-byte message with the X Layer precompile.
    /// @dev Returns false for wrong lengths, and when the precompile is not active (it then returns no data).
    function verifyMLDSA65(bytes calldata publicKey, bytes calldata signature, bytes32 message)
        public
        view
        returns (bool)
    {
        if (publicKey.length != PK_LEN || signature.length != SIG_LEN) return false;
        (bool ok, bytes memory out) = MLDSA65_PRECOMPILE.staticcall(abi.encodePacked(publicKey, signature, message));
        return ok && out.length == 32 && abi.decode(out, (uint256)) == 1;
    }
}
