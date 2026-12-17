// SPDX-License-Identifier: Apache-2.0
pragma solidity ^0.8.26;

import {
    EscrowBatchSettlementV2Bench,
    GasBombSmartWallet,
    MockBaseUSDC,
    SmartWallet1of1,
    SmartWallet2of3MultiSig,
    SmartWalletSessionKey
} from "../src/EscrowBatchSettlementV2Bench.sol";

interface Vm {
    function addr(uint256 privateKey) external returns (address);
    function sign(uint256 privateKey, bytes32 digest) external returns (uint8 v, bytes32 r, bytes32 s);
    function prank(address) external;
    function startPrank(address) external;
    function stopPrank() external;
    function warp(uint256) external;
}

contract SmartWalletBenchmarkTest {
    Vm constant vm = Vm(address(uint160(uint256(keccak256("hevm cheat code")))));

    event GasMetric(string name, uint256 kTenants, uint256 gasUsed, uint256 settled, uint256 skipped);

    MockBaseUSDC usdc;
    EscrowBatchSettlementV2Bench escrow;
    address provider = address(0xBEEF01);

    function setUp() public {
        vm.warp(1_760_000_000);
        usdc = new MockBaseUSDC();
        escrow = new EscrowBatchSettlementV2Bench();
        usdc.mint(address(this), 1_000_000_000_000); // 1M USDC (6 decimals)
        usdc.approve(address(escrow), type(uint256).max);
    }

    function _signEOA(uint256 pk, bytes32 digest) internal returns (bytes memory) {
        (uint8 v, bytes32 r, bytes32 s) = vm.sign(pk, digest);
        return abi.encodePacked(r, s, v);
    }

    function _deployTenant(uint8 signerKind, uint256 pk1, uint256 pk2, uint256 pk3) internal returns (address) {
        address o1 = vm.addr(pk1);
        if (signerKind == 0) return o1;
        if (signerKind == 1) return address(new SmartWallet1of1(o1));
        if (signerKind == 2) return address(new SmartWallet2of3MultiSig(o1, vm.addr(pk2), vm.addr(pk3)));
        return address(new SmartWalletSessionKey(o1, vm.addr(pk2), uint64(block.timestamp + 86400)));
    }

    function _signForKind(uint8 signerKind, uint256 pk1, uint256 pk2, bytes32 digest) internal returns (bytes memory) {
        if (signerKind == 2) return bytes.concat(_signEOA(pk1, digest), _signEOA(pk2, digest));
        if (signerKind == 3) return _signEOA(pk2, digest);
        return _signEOA(pk1, digest);
    }

    function _runMultiTenantSuite(string memory label, uint8 signerKind, uint256 k) internal {
        EscrowBatchSettlementV2Bench.TokenCumulativeVoucher[] memory vCold =
            new EscrowBatchSettlementV2Bench.TokenCumulativeVoucher[](k);
        uint256[] memory tCold = new uint256[](k);
        bytes[] memory sCold = new bytes[](k);

        EscrowBatchSettlementV2Bench.TokenCumulativeVoucher[] memory vWarm =
            new EscrowBatchSettlementV2Bench.TokenCumulativeVoucher[](k);
        uint256[] memory tWarm = new uint256[](k);
        bytes[] memory sWarm = new bytes[](k);

        for (uint256 i = 0; i < k; ++i) {
            uint256 pk1 = 0x1000 + uint256(signerKind) * 100_000 + k * 1000 + i * 3 + 1;
            address tenant = _deployTenant(signerKind, pk1, pk1 + 1, pk1 + 2);
            escrow.depositTokenFor(address(usdc), tenant, 100_000_000); // 100 USDC

            vCold[i] = EscrowBatchSettlementV2Bench.TokenCumulativeVoucher({
                client: tenant,
                provider: provider,
                token: address(usdc),
                channelId: k * 1000 + i + 1,
                cumulativeAuthorized: 50_000_000,
                maxCallCost: 100_000,
                nonce: 1,
                expiry: uint64(block.timestamp + 3600)
            });
            tCold[i] = 1_000_000;
            sCold[i] = _signForKind(signerKind, pk1, pk1 + 1, escrow.tokenVoucherDigest(vCold[i]));

            vWarm[i] = EscrowBatchSettlementV2Bench.TokenCumulativeVoucher({
                client: tenant,
                provider: provider,
                token: address(usdc),
                channelId: k * 1000 + i + 1,
                cumulativeAuthorized: 50_000_000,
                maxCallCost: 100_000,
                nonce: 2,
                expiry: uint64(block.timestamp + 3600)
            });
            tWarm[i] = 2_000_000;
            sWarm[i] = _signForKind(signerKind, pk1, pk1 + 1, escrow.tokenVoucherDigest(vWarm[i]));
        }

        {
            uint256 g0 = gasleft();
            (, uint256 scCold, uint256 skCold) = escrow.settleBatchTokenSafe(vCold, tCold, sCold);
            uint256 gasCold = g0 - gasleft();
            require(scCold == k && skCold == 0, "cold mismatch");
            emit GasMetric(string.concat(label, "_cold"), k, gasCold, scCold, skCold);
        }
        {
            uint256 g1 = gasleft();
            (, uint256 scWarm, uint256 skWarm) = escrow.settleBatchTokenSafe(vWarm, tWarm, sWarm);
            uint256 gasWarm = g1 - gasleft();
            require(scWarm == k && skWarm == 0, "warm mismatch");
            emit GasMetric(string.concat(label, "_warm"), k, gasWarm, scWarm, skWarm);
        }
    }

    function testBenchmarkAllSignersAndBatchSizes() public {
        uint256[6] memory ks = [uint256(1), 5, 10, 25, 50, 100];
        for (uint256 j = 0; j < ks.length; ++j) {
            _runMultiTenantSuite("eoa_eip712", 0, ks[j]);
            _runMultiTenantSuite("erc1271_1of1", 1, ks[j]);
            _runMultiTenantSuite("erc1271_2of3_safe", 2, ks[j]);
            _runMultiTenantSuite("erc1271_session_key", 3, ks[j]);
        }
    }

    function testOnboardingAndClaimGas() public {
        // 1. EOA onboarding: approve + depositToken (2 separate txs)
        address eoa = vm.addr(0xABCD01);
        usdc.mint(eoa, 100_000_000);
        vm.startPrank(eoa);
        uint256 gA = gasleft();
        usdc.approve(address(escrow), 50_000_000);
        uint256 gasApprove = gA - gasleft();

        uint256 gD = gasleft();
        escrow.depositToken(address(usdc), 50_000_000);
        uint256 gasDeposit = gD - gasleft();
        vm.stopPrank();
        emit GasMetric("eoa_approve", 1, gasApprove, 1, 0);
        emit GasMetric("eoa_deposit_token", 1, gasDeposit, 1, 0);

        // 2. Smart Wallet atomic executeBatch([approve, depositToken])
        SmartWallet1of1 sw = new SmartWallet1of1(eoa);
        usdc.mint(address(sw), 100_000_000);
        address[] memory targets = new address[](2);
        bytes[] memory calls = new bytes[](2);
        targets[0] = address(usdc);
        calls[0] = abi.encodeWithSelector(MockBaseUSDC.approve.selector, address(escrow), 50_000_000);
        targets[1] = address(escrow);
        calls[1] = abi.encodeWithSelector(EscrowBatchSettlementV2Bench.depositToken.selector, address(usdc), 50_000_000);

        uint256 gB = gasleft();
        sw.executeBatch(targets, calls);
        uint256 gasAtomicBatch = gB - gasleft();
        emit GasMetric("smart_wallet_atomic_onboard", 1, gasAtomicBatch, 1, 0);

        // 3. O(1) claimAllTokenRevenue after settling 50 tenants
        _runMultiTenantSuite("claim_prep", 1, 50);
        vm.prank(provider);
        uint256 gC = gasleft();
        escrow.claimAllTokenRevenue(address(usdc));
        uint256 gasClaim = gC - gasleft();
        emit GasMetric("provider_claim_all_usdc", 50, gasClaim, 1, 0);
    }

    function testGasBombDoSIsolationIn50TenantBatch() public {
        uint256 k = 50;
        EscrowBatchSettlementV2Bench.TokenCumulativeVoucher[] memory vouchers =
            new EscrowBatchSettlementV2Bench.TokenCumulativeVoucher[](k);
        uint256[] memory totals = new uint256[](k);
        bytes[] memory sigs = new bytes[](k);

        GasBombSmartWallet attacker = new GasBombSmartWallet();
        escrow.depositTokenFor(address(usdc), address(attacker), 100_000_000);

        for (uint256 i = 0; i < k; ++i) {
            address tenant;
            uint256 pk = 0x90000 + i + 1;
            if (i == 17) {
                tenant = address(attacker);
            } else {
                tenant = address(new SmartWallet1of1(vm.addr(pk)));
                escrow.depositTokenFor(address(usdc), tenant, 100_000_000);
            }
            vouchers[i] = EscrowBatchSettlementV2Bench.TokenCumulativeVoucher({
                client: tenant,
                provider: provider,
                token: address(usdc),
                channelId: 500 + i,
                cumulativeAuthorized: 10_000_000,
                maxCallCost: 100_000,
                nonce: 1,
                expiry: uint64(block.timestamp + 3600)
            });
            totals[i] = 1_000_000;
            sigs[i] = _signEOA(pk, escrow.tokenVoucherDigest(vouchers[i]));
        }

        // 1. Safe bounded-gas staticcall settles ALL 49 honest tenants cleanly and skips only the gas bomb!
        uint256 g0 = gasleft();
        (uint256 delta, uint256 settled, uint256 skipped) = escrow.settleBatchTokenSafe(vouchers, totals, sigs);
        uint256 gasSafe = g0 - gasleft();
        require(settled == 49 && skipped == 1 && delta == 49_000_000, "isolation failed");
        emit GasMetric("dos_safe_49_honest_1_bomb", 50, gasSafe, settled, skipped);

        // 2. Naive unbounded ERC-1271 batch runs out of gas and reverts ALL 50 tenants!
        bool naiveReverted = false;
        try escrow.settleBatchTokenNaiveUnbounded{gas: 2_500_000}(vouchers, totals, sigs) {
            naiveReverted = false;
        } catch {
            naiveReverted = true;
        }
        require(naiveReverted, "naive should revert on gas bomb");
        emit GasMetric("dos_naive_reverted_all_50", 50, 2_500_000, 0, 50);
    }
}
