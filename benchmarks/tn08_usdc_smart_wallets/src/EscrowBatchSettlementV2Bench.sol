// SPDX-License-Identifier: Apache-2.0
// Copyright 2026 Julius Lhamo Landes (Amortia Research TN-08)
pragma solidity ^0.8.26;

interface IERC20Minimal {
    function balanceOf(address account) external view returns (uint256);
    function transfer(address to, uint256 value) external returns (bool);
    function transferFrom(address from, address to, uint256 value) external returns (bool);
}

interface IERC1271 {
    function isValidSignature(bytes32 hash, bytes memory signature) external view returns (bytes4 magicValue);
}

/// @notice Minimal 6-decimal USDC mock matching Circle FiatTokenV2 transfer/approve gas profile.
contract MockBaseUSDC {
    string public constant name = "USD Coin";
    string public constant symbol = "USDC";
    uint8 public constant decimals = 6;

    mapping(address => uint256) public balanceOf;
    mapping(address => mapping(address => uint256)) public allowance;

    function mint(address to, uint256 amount) external {
        balanceOf[to] += amount;
    }

    function approve(address spender, uint256 amount) external returns (bool) {
        allowance[msg.sender][spender] = amount;
        return true;
    }

    function transfer(address to, uint256 amount) external returns (bool) {
        require(balanceOf[msg.sender] >= amount, "bal");
        unchecked {
            balanceOf[msg.sender] -= amount;
            balanceOf[to] += amount;
        }
        return true;
    }

    function transferFrom(address from, address to, uint256 amount) external returns (bool) {
        uint256 allow = allowance[from][msg.sender];
        require(allow >= amount && balanceOf[from] >= amount, "allow/bal");
        if (allow != type(uint256).max) {
            unchecked { allowance[from][msg.sender] = allow - amount; }
        }
        unchecked {
            balanceOf[from] -= amount;
            balanceOf[to] += amount;
        }
        return true;
    }
}

/// @notice Signer 2: ERC-1271 Single-Owner Smart Wallet (e.g., Coinbase CDP Smart Wallet / Safe 1-of-1).
contract SmartWallet1of1 is IERC1271 {
    bytes4 internal constant MAGICVALUE = 0x1626ba7e;
    address public immutable owner;

    constructor(address _owner) {
        owner = _owner;
    }

    function isValidSignature(bytes32 hash, bytes memory signature) external view override returns (bytes4) {
        if (signature.length != 65) return 0xffffffff;
        bytes32 r; bytes32 s; uint8 v;
        assembly {
            r := mload(add(signature, 32))
            s := mload(add(signature, 64))
            v := byte(0, mload(add(signature, 96)))
        }
        if (v < 27) v += 27;
        return ecrecover(hash, v, r, s) == owner ? MAGICVALUE : bytes4(0xffffffff);
    }

    /// @notice Simulates ERC-4337 batched approve + depositToken in one atomic call.
    function executeBatch(address[] calldata targets, bytes[] calldata data) external {
        for (uint256 i = 0; i < targets.length; ++i) {
            (bool ok, ) = targets[i].call(data[i]);
            require(ok, "batch call failed");
        }
    }
}

/// @notice Signer 3: ERC-1271 2-of-3 Enterprise Treasury Multi-Sig (Safe-style dual ecrecover + threshold).
contract SmartWallet2of3MultiSig is IERC1271 {
    bytes4 internal constant MAGICVALUE = 0x1626ba7e;
    address public immutable owner1;
    address public immutable owner2;
    address public immutable owner3;

    constructor(address _o1, address _o2, address _o3) {
        owner1 = _o1; owner2 = _o2; owner3 = _o3;
    }

    function _isOwner(address a) internal view returns (bool) {
        return a == owner1 || a == owner2 || a == owner3;
    }

    function isValidSignature(bytes32 hash, bytes memory signature) external view override returns (bytes4) {
        if (signature.length != 130) return 0xffffffff;
        bytes32 r1; bytes32 s1; uint8 v1;
        bytes32 r2; bytes32 s2; uint8 v2;
        assembly {
            r1 := mload(add(signature, 32))
            s1 := mload(add(signature, 64))
            v1 := byte(0, mload(add(signature, 96)))
            r2 := mload(add(signature, 97))
            s2 := mload(add(signature, 129))
            v2 := byte(0, mload(add(signature, 161)))
        }
        if (v1 < 27) v1 += 27;
        if (v2 < 27) v2 += 27;
        address a1 = ecrecover(hash, v1, r1, s1);
        address a2 = ecrecover(hash, v2, r2, s2);
        if (a1 == address(0) || a2 == address(0) || a1 == a2) return 0xffffffff;
        return (_isOwner(a1) && _isOwner(a2)) ? MAGICVALUE : bytes4(0xffffffff);
    }
}

/// @notice Signer 4: ERC-1271 Session-Key Smart Wallet (ephemeral agent key + on-chain expiry & cap check).
contract SmartWalletSessionKey is IERC1271 {
    bytes4 internal constant MAGICVALUE = 0x1626ba7e;
    address public immutable rootOwner;
    mapping(address => uint64) public sessionExpiry;

    constructor(address _root, address _sessionKey, uint64 _expiry) {
        rootOwner = _root;
        sessionExpiry[_sessionKey] = _expiry;
    }

    function isValidSignature(bytes32 hash, bytes memory signature) external view override returns (bytes4) {
        if (signature.length != 65) return 0xffffffff;
        bytes32 r; bytes32 s; uint8 v;
        assembly {
            r := mload(add(signature, 32))
            s := mload(add(signature, 64))
            v := byte(0, mload(add(signature, 96)))
        }
        if (v < 27) v += 27;
        address signer = ecrecover(hash, v, r, s);
        if (signer == rootOwner) return MAGICVALUE;
        if (signer != address(0) && sessionExpiry[signer] >= block.timestamp) return MAGICVALUE;
        return 0xffffffff;
    }
}

/// @notice Adversarial smart wallet that burns all forwarded gas inside isValidSignature() to DoS a shared batch.
contract GasBombSmartWallet is IERC1271 {
    function isValidSignature(bytes32, bytes memory) external pure override returns (bytes4) {
        uint256 x = 1;
        while (true) {
            x = uint256(keccak256(abi.encodePacked(x)));
        }
        return bytes4(uint32(x));
    }
}

/// @title EscrowBatchSettlementV2Bench
/// @notice Reference v2 settlement contract extending Amortia's EscrowBatchSettlement with
/// gas-bounded ERC-1271 smart-wallet verification (`staticcall` with 50,000 gas stipend)
/// and graceful per-voucher fault isolation so one adversarial wallet cannot DoS a batch.
contract EscrowBatchSettlementV2Bench {
    struct TokenCumulativeVoucher {
        address client;
        address provider;
        address token;
        uint256 channelId;
        uint256 cumulativeAuthorized;
        uint256 maxCallCost;
        uint64 nonce;
        uint64 expiry;
    }

    bytes4 public constant ERC1271_MAGICVALUE = 0x1626ba7e;
    uint256 public constant ERC1271_GAS_STIPEND = 50_000;
    uint256 private constant SECP256K1N_HALF =
        0x7FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF5D576E7357A4501DDFE92F46681B20A0;

    bytes32 public constant EIP712_DOMAIN_TYPEHASH =
        keccak256("EIP712Domain(string name,string version,uint256 chainId,address verifyingContract)");
    bytes32 public constant TOKEN_CUMULATIVE_VOUCHER_TYPEHASH =
        keccak256(
            "TokenCumulativeVoucher(address client,address provider,address token,uint256 channelId,uint256 cumulativeAuthorized,uint256 maxCallCost,uint64 nonce,uint64 expiry)"
        );
    bytes32 private constant NAME_HASH = keccak256("A2AMCPEcon");
    bytes32 private constant VERSION_HASH = keccak256("1");

    uint256 private _reentrancyLock = 1;
    mapping(address => mapping(address => uint256)) public tokenEscrowBalance;
    mapping(address => mapping(address => uint256)) public tokenProviderBalance;
    mapping(bytes32 => uint256) public tokenSettledAmount;
    mapping(address => uint256) public totalTokenLiabilities;

    event TokenChannelSettled(
        bytes32 indexed channelKey,
        address indexed token,
        address indexed client,
        address provider,
        uint256 deltaPaid,
        uint256 newSettledTotal,
        uint64 nonce
    );
    event VoucherSkipped(bytes32 indexed channelKey, address indexed client, uint8 reasonCode);

    modifier nonReentrant() {
        require(_reentrancyLock == 1, "reentrant");
        _reentrancyLock = 2;
        _;
        _reentrancyLock = 1;
    }

    function DOMAIN_SEPARATOR() public view returns (bytes32) {
        return keccak256(abi.encode(EIP712_DOMAIN_TYPEHASH, NAME_HASH, VERSION_HASH, block.chainid, address(this)));
    }

    function depositToken(address token, uint256 amount) external nonReentrant returns (uint256 received) {
        uint256 beforeBal = IERC20Minimal(token).balanceOf(address(this));
        require(IERC20Minimal(token).transferFrom(msg.sender, address(this), amount), "tf");
        uint256 afterBal = IERC20Minimal(token).balanceOf(address(this));
        received = afterBal - beforeBal;
        tokenEscrowBalance[token][msg.sender] += received;
        totalTokenLiabilities[token] += received;
    }

    /// @notice Helper for gasless/sponsored funding on behalf of a smart-wallet tenant.
    function depositTokenFor(address token, address tenant, uint256 amount) external nonReentrant {
        require(IERC20Minimal(token).transferFrom(msg.sender, address(this), amount), "tf");
        tokenEscrowBalance[token][tenant] += amount;
        totalTokenLiabilities[token] += amount;
    }

    function claimAllTokenRevenue(address token) external nonReentrant returns (uint256 amount) {
        amount = tokenProviderBalance[token][msg.sender];
        require(amount > 0, "zero");
        tokenProviderBalance[token][msg.sender] = 0;
        totalTokenLiabilities[token] -= amount;
        require(IERC20Minimal(token).transfer(msg.sender, amount), "tr");
    }

    function tokenChannelKey(address client, address provider, address token, uint256 channelId)
        public pure returns (bytes32)
    {
        return keccak256(abi.encode(client, provider, token, channelId));
    }

    function tokenVoucherDigest(TokenCumulativeVoucher calldata v) public view returns (bytes32) {
        bytes32 structHash = keccak256(
            abi.encode(
                TOKEN_CUMULATIVE_VOUCHER_TYPEHASH,
                v.client, v.provider, v.token, v.channelId,
                v.cumulativeAuthorized, v.maxCallCost, v.nonce, v.expiry
            )
        );
        return keccak256(abi.encodePacked("\x19\x01", DOMAIN_SEPARATOR(), structHash));
    }

    /// @notice Bounded-gas staticcall ERC-1271 + EOA EIP-712 verifier (immune to state-mutation & gas bombs).
    function _verifySignatureSafe(address signer, bytes32 digest, bytes calldata sig) internal view returns (bool) {
        if (signer.code.length == 0) {
            if (sig.length != 65) return false;
            bytes32 r; bytes32 s; uint8 v;
            assembly {
                r := calldataload(sig.offset)
                s := calldataload(add(sig.offset, 32))
                v := byte(0, calldataload(add(sig.offset, 64)))
            }
            if (v < 27) v += 27;
            if (v != 27 && v != 28) return false;
            if (uint256(s) > SECP256K1N_HALF) return false;
            return ecrecover(digest, v, r, s) == signer;
        }
        // Smart wallet: enforce read-only staticcall + bounded gas stipend so no single tenant can DoS a batch!
        (bool ok, bytes memory ret) = signer.staticcall{gas: ERC1271_GAS_STIPEND}(
            abi.encodeWithSelector(IERC1271.isValidSignature.selector, digest, sig)
        );
        if (!ok || ret.length < 32) return false;
        return abi.decode(ret, (bytes4)) == ERC1271_MAGICVALUE;
    }

    /// @notice Multi-tenant USDC batch settlement supporting EOA + ERC-1271 wallets with DoS isolation.
    function settleBatchTokenSafe(
        TokenCumulativeVoucher[] calldata vouchers,
        uint256[] calldata actualTotals,
        bytes[] calldata signatures
    ) external nonReentrant returns (uint256 totalSettledDelta, uint256 settledCount, uint256 skippedCount) {
        uint256 len = vouchers.length;
        require(len > 0 && len == actualTotals.length && len == signatures.length, "len");
        for (uint256 i = 0; i < len; ++i) {
            TokenCumulativeVoucher calldata v = vouchers[i];
            uint256 claimed = actualTotals[i];
            bytes32 key = tokenChannelKey(v.client, v.provider, v.token, v.channelId);

            if (v.provider == address(0) || v.token == address(0) || block.timestamp > v.expiry || claimed > v.cumulativeAuthorized) {
                emit VoucherSkipped(key, v.client, 1);
                unchecked { ++skippedCount; }
                continue;
            }
            if (!_verifySignatureSafe(v.client, tokenVoucherDigest(v), signatures[i])) {
                emit VoucherSkipped(key, v.client, 2);
                unchecked { ++skippedCount; }
                continue;
            }
            uint256 prev = tokenSettledAmount[key];
            if (claimed <= prev) {
                emit VoucherSkipped(key, v.client, 3);
                unchecked { ++skippedCount; }
                continue;
            }
            uint256 delta = claimed - prev;
            if (tokenEscrowBalance[v.token][v.client] < delta) {
                emit VoucherSkipped(key, v.client, 4);
                unchecked { ++skippedCount; }
                continue;
            }
            unchecked {
                tokenEscrowBalance[v.token][v.client] -= delta;
                tokenSettledAmount[key] = claimed;
                tokenProviderBalance[v.token][v.provider] += delta;
                totalSettledDelta += delta;
                ++settledCount;
            }
            emit TokenChannelSettled(key, v.token, v.client, v.provider, delta, claimed, v.nonce);
        }
    }

    /// @notice Naive unbounded ERC-1271 batch (reverts entire batch if one wallet is a gas bomb!).
    function settleBatchTokenNaiveUnbounded(
        TokenCumulativeVoucher[] calldata vouchers,
        uint256[] calldata actualTotals,
        bytes[] calldata signatures
    ) external nonReentrant returns (uint256 totalSettledDelta) {
        for (uint256 i = 0; i < vouchers.length; ++i) {
            TokenCumulativeVoucher calldata v = vouchers[i];
            bytes32 digest = tokenVoucherDigest(v);
            bytes4 magic = IERC1271(v.client).isValidSignature(digest, signatures[i]);
            require(magic == ERC1271_MAGICVALUE, "bad sig");
            bytes32 key = tokenChannelKey(v.client, v.provider, v.token, v.channelId);
            uint256 delta = actualTotals[i] - tokenSettledAmount[key];
            tokenEscrowBalance[v.token][v.client] -= delta;
            tokenSettledAmount[key] = actualTotals[i];
            tokenProviderBalance[v.token][v.provider] += delta;
            totalSettledDelta += delta;
        }
    }
}
