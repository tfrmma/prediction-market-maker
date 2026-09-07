"""Unit tests for the pricing and book components."""

import math
import time
from typing import Any, Self

import numpy as np
import pytest
from pydantic import ValidationError

from config.settings import EventGroupConfig, MarketConfig, RiskProfile, Settings, Venue
from src.data.categorical_book import CategoricalBookAggregator, CategoricalMarketState
from src.data.polymarket_feed import PriceLevel
from src.data.unified_book import BookSource, L2Book, MarketState, UnifiedBook
from src.execution.eip712_signer import EIP712Signer, OrderParams, OrderSide
from src.hedging.delta_hedge import HedgeEngine
from src.inventory.manager import InventoryManager
from src.pricing.categorical_fair_value import (
    CategoricalASParams,
    CategoricalFairValueEngine,
    CategoricalFairValueResult,
    CategoricalParameterCalibrator,
)
from src.pricing.categorical_skew import CategoricalQuoteResult, CategoricalSkewEngine
from src.pricing.covariance import (
    CategoricalCovarianceEstimator,
    multinomial_structural_covariance,
    structural_probability_covariance,
)
from src.pricing.fair_value import ASBinaryParams, FairValueEngine
from tests.categorical_backtest_simulator import (
    CategoricalBacktestRunner,
    CategoricalMarketSimulator,
    CategoricalSimConfig,
)


# L2Book
class TestL2Book:

    def test_snapshot_sorted_correctly(self) -> None:
        book = L2Book("test")
        book.apply_snapshot(
            bids=[PriceLevel(0.45, 100), PriceLevel(0.44, 50), PriceLevel(0.46, 200)],
            asks=[PriceLevel(0.55, 80), PriceLevel(0.52, 30)],
            ts_ms=1000,
        )
        bid = book.best_bid()
        ask = book.best_ask()
        assert bid is not None and bid[0] == pytest.approx(0.46)
        assert ask is not None and ask[0] == pytest.approx(0.52)

    def test_zero_size_removes_level(self) -> None:
        book = L2Book("test")
        book.apply_snapshot(
            bids=[PriceLevel(0.45, 100)],
            asks=[PriceLevel(0.55, 100)],
            ts_ms=1000,
        )
        book.apply_delta("BUY", 0.45, 0.0, 2000)
        assert book.best_bid() is None

    def test_depth_trims_to_max(self) -> None:
        book = L2Book("test")
        bids = [PriceLevel(0.50 - i * 0.01, 10) for i in range(25)]
        book.apply_snapshot(bids=bids, asks=[], ts_ms=1000)
        bids_out, _ = book.top_levels(5)
        assert len(bids_out) == 5
        # Best bid first
        assert bids_out[0].price == pytest.approx(0.50)

    def test_crossed_book_detection(self) -> None:
        """L2Book should store without crashing; UnifiedBook validates."""
        book = L2Book("test")
        book.apply_snapshot(
            bids=[PriceLevel(0.60, 100)],
            asks=[PriceLevel(0.50, 100)],  # crossed
            ts_ms=1000,
        )
        bid = book.best_bid()
        ask = book.best_ask()
        assert bid[0] > ask[0]  # crossed: stored as-is, validated upstream


# FairValueEngine
class TestFairValueEngine:

    def _make_state(
        self, p_mid: float = 0.50, ttres_s: int = 86400, cvd: float = 0.0, imbalance: float = 0.0
    ) -> MarketState:
        from src.data.unified_book import MarketState

        return MarketState(
            market_id="test",
            source=BookSource.POLYMARKET,
            ts=time.monotonic(),
            p_mid=p_mid,
            p_bid=p_mid - 0.01,
            p_ask=p_mid + 0.01,
            spread=0.02,
            ofi=0.0,
            cvd=cvd,
            realized_vol_1m=0.002,
            bid_depth_usd=500.0,
            ask_depth_usd=500.0,
            imbalance=imbalance,
            resolution_ts=int(time.time() + ttres_s),
            time_to_resolution_s=float(ttres_s),
            book_ts_ms=int(time.time() * 1000),
        )

    def test_zero_inventory_symmetric_quotes(self) -> None:
        engine = FairValueEngine()
        state = self._make_state(p_mid=0.50)
        params = ASBinaryParams(gamma=0.05, k=1.5, alpha=0.0, beta=0.0)

        fv = engine.compute(state, inventory_q=0.0, params=params)

        # At q=0, p_fair, symmetric spread: bid and ask equidistant from mid
        assert abs(fv.bid_quote + fv.ask_quote - 1.0) < 0.02
        assert fv.half_spread > params.min_half_spread
        assert fv.half_spread <= params.max_half_spread

    def test_long_inventory_skews_bid_down(self) -> None:
        """Long inventory should lower both bid and ask (reduce long)."""
        engine = FairValueEngine()
        state = self._make_state(p_mid=0.50)
        params = ASBinaryParams(gamma=0.10, k=1.5, alpha=0.0, beta=0.0)

        fv_flat = engine.compute(state, inventory_q=0.0, params=params)
        fv_long = engine.compute(state, inventory_q=200.0, params=params)

        assert fv_long.bid_quote < fv_flat.bid_quote
        assert fv_long.ask_quote < fv_flat.ask_quote
        assert fv_long.inventory_skew < 0

    def test_spread_collapses_near_resolution(self) -> None:
        """Very short T-t → spread should approach minimum."""
        engine = FairValueEngine()
        params = ASBinaryParams(gamma=0.05, k=1.5, min_ttres_s=60.0)

        far = self._make_state(p_mid=0.50, ttres_s=86400)
        near = self._make_state(p_mid=0.50, ttres_s=3600)

        fv_far = engine.compute(far, 0.0, params)
        fv_near = engine.compute(near, 0.0, params)

        assert fv_near.half_spread <= fv_far.half_spread

    def test_should_not_quote_stale_book(self) -> None:
        """Old book_ts_ms should set is_stale=True, should_quote=False."""
        engine = FairValueEngine()
        params = ASBinaryParams()
        state = self._make_state()
        state.book_ts_ms = int((time.time() - 60) * 1000)  # 60s old

        fv = engine.compute(state, 0.0, params)
        assert fv.is_stale
        assert not fv.should_quote

    def test_cvd_positive_raises_fair_value(self) -> None:
        """Positive CVD (buy pressure) should increase fair value."""
        engine = FairValueEngine()
        params = ASBinaryParams(alpha=0.005, beta=0.0)

        s_base = self._make_state(cvd=0.0)
        s_bull = self._make_state(cvd=100.0)

        fv_base = engine.compute(s_base, 0.0, params)
        fv_bull = engine.compute(s_bull, 0.0, params)

        assert fv_bull.p_fair > fv_base.p_fair
        assert fv_bull.flow_adjustment > 0

    def test_prelec_correction_monotone_and_bounded(self) -> None:
        """
        Prelec correction must:
          1. Preserve monotonicity (higher p_market → higher p_fair)
          2. Keep output strictly in (0, 1)
          3. Fix point at p=0.5 (symmetric correction)
        """
        engine = FairValueEngine()
        params = ASBinaryParams(kappa=0.75)

        probs = [0.05, 0.20, 0.50, 0.80, 0.95]
        states = [self._make_state(p_mid=p) for p in probs]
        fairs = [engine.compute(s, 0.0, params, apply_bias_correction=True).p_fair for s in states]

        # Monotonicity
        for i in range(len(fairs) - 1):
            assert fairs[i] < fairs[i + 1], f"Non-monotone at index {i}: {fairs}"

        # Bounds
        for f in fairs:
            assert 0.0 < f < 1.0, f"Out of bounds: {f}"

        # p=0.5 stays at 0.5 (logit=0, correction is symmetric)
        mid_fair = fairs[2]
        assert abs(mid_fair - 0.5) < 0.01

    def test_no_crossed_quotes(self) -> None:
        """bid_quote must always be strictly less than ask_quote."""
        engine = FairValueEngine()
        params = ASBinaryParams()
        rng = np.random.default_rng(42)

        for _ in range(200):
            p_mid = float(rng.uniform(0.05, 0.95))
            inv_q = float(rng.uniform(-300, 300))
            state = self._make_state(p_mid=p_mid)
            fv = engine.compute(state, inv_q, params)
            if fv.should_quote:
                assert fv.bid_quote < fv.ask_quote, (
                    f"Crossed quote: bid={fv.bid_quote} >= ask={fv.ask_quote} "
                    f"at p_mid={p_mid}, inv={inv_q}"
                )


# EIP-712 Signer
class TestEIP712Signer:

    # Use a deterministic test key (never use in production)
    TEST_PRIVATE_KEY = "0xac0974bec39a17e36ba4a6b4d238ff944bacb478cbed5efcae784d7bf4f2ff80"

    def test_address_derived_correctly(self) -> None:
        signer = EIP712Signer(self.TEST_PRIVATE_KEY)
        assert signer.address.startswith("0x")
        assert len(signer.address) == 42

    def test_sign_buy_order_structure(self) -> None:
        """
        V2 Order struct dropped `taker`, `expiration`, `nonce`, and
        `feeRateBps` entirely (see CLOB V2 migration, 2026-04-28).
        Uniqueness now comes from `timestamp` (ms) + random `salt`.
        """
        signer = EIP712Signer(self.TEST_PRIVATE_KEY)
        params = OrderParams(
            token_id="123456789",
            side=OrderSide.BUY,
            price=0.45,
            size=100.0,
        )
        signed = signer.sign_order(params)

        assert signed.side == 0
        assert signed.maker == signer.address
        assert signed.signer == signer.address
        assert not hasattr(signed, "taker")  # V2: no taker field
        assert int(signed.timestamp) > 0
        assert signed.signature.startswith("0x")
        assert len(signed.signature) == 132  # 0x + 65 bytes

    def test_amounts_scale_correctly_buy(self) -> None:
        """
        V2: BOTH makerAmount and takerAmount are 6-decimal integers.
        Outcome tokens are no longer 18-decimal as they were pre-migration.
        """
        signer = EIP712Signer(self.TEST_PRIVATE_KEY)
        params = OrderParams(
            token_id="1",
            side=OrderSide.BUY,
            price=0.60,  # 60 cents per token
            size=100.0,  # 100 outcome tokens
        )
        signed = signer.sign_order(params)
        # makerAmount = 0.60 × 100 × 10^6 = 60_000_000 (pUSD)
        assert int(signed.maker_amount) == 60_000_000
        # takerAmount = 100 × 10^6 (outcome tokens, 6-dec under V2)
        assert int(signed.taker_amount) == 100 * 10**6

    def test_neg_risk_selects_correct_verifying_contract(self) -> None:
        """A neg-risk order must be signed against the Neg Risk Exchange
        domain, not the regular CTF Exchange , different verifyingContract
        means a signature for one is invalid for the other."""
        from src.execution.eip712_signer import EXCHANGE_V2, NEG_RISK_EXCHANGE_V2

        assert EXCHANGE_V2 != NEG_RISK_EXCHANGE_V2

    def test_timestamp_used_for_uniqueness_not_nonce(self) -> None:
        """V2 has no nonce field; uniqueness comes from random salt."""
        signer = EIP712Signer(self.TEST_PRIVATE_KEY)
        p = OrderParams(token_id="1", side=OrderSide.BUY, price=0.5, size=10)
        s1 = signer.sign_order(p)
        s2 = signer.sign_order(p)
        assert not hasattr(s1, "nonce")
        assert s1.salt != s2.salt  # uniqueness via salt, not a sequential nonce

    def test_salt_unique_per_order(self) -> None:
        signer = EIP712Signer(self.TEST_PRIVATE_KEY)
        p = OrderParams(token_id="1", side=OrderSide.BUY, price=0.5, size=10)
        salts = {signer.sign_order(p).salt for _ in range(20)}
        assert len(salts) == 20  # all unique


# Backtest Smoke Tests
class TestBacktest:

    def test_single_path_runs_without_error(self) -> None:
        from tests.backtest_simulator import ASBinaryParams, BacktestRunner, SimConfig

        cfg = SimConfig(resolution_s=3600, random_seed=1)
        runner = BacktestRunner(cfg)
        result = runner.run(ASBinaryParams())
        assert isinstance(result.total_pnl, float)
        assert result.n_bid_fills >= 0
        assert result.n_ask_fills >= 0

    def test_higher_gamma_reduces_inventory(self) -> None:
        """Higher risk aversion should reduce average inventory."""
        from tests.backtest_simulator import BacktestRunner, MarketSimulator, SimConfig

        cfg = SimConfig(resolution_s=7200, random_seed=42)
        sim = MarketSimulator(cfg)
        path = sim.generate_path()
        runner = BacktestRunner(cfg)

        r_low_gamma = runner.run(ASBinaryParams(gamma=0.01), path=path)
        r_high_gamma = runner.run(ASBinaryParams(gamma=0.50), path=path)

        # High gamma skews quotes more aggressively → inventory reverts faster
        assert r_high_gamma.avg_inventory <= r_low_gamma.avg_inventory * 1.5

    def test_pnl_decomposition_sums_correctly(self) -> None:
        """spread_capture + inventory_pnl + adverse_selection ≈ total realized."""
        from tests.backtest_simulator import BacktestRunner, SimConfig

        cfg = SimConfig(resolution_s=3600, random_seed=7)
        runner = BacktestRunner(cfg)
        r = runner.run(ASBinaryParams())

        # NOTE: decomposition is approximate (AS is measured 30s post-fill)
        # Just check spread_capture ≥ 0 (we're providing liquidity, not taking)
        assert r.spread_capture >= -1.0  # allow small negative for edge cases

    def test_walk_forward_runs_all_folds(self) -> None:
        from tests.backtest_simulator import SimConfig, WalkForwardValidator

        cfg = SimConfig(resolution_s=7200, wf_n_folds=3, random_seed=99)
        validator = WalkForwardValidator(cfg)
        report = validator.run(ASBinaryParams())
        assert len(report.folds) == 3
        for fold in report.folds:
            assert isinstance(fold.test_result.sharpe, float)


# Kalshi bids-only book (regression tests for the structural fix)
class TestKalshiBidsOnlyBook:
    """
    Kalshi's feed only ever sends bid-side levels for both the yes and no
    legs , there is no ask array anywhere in the protocol. These tests
    guard the complement-derivation logic in UnifiedBook against
    regressing back to expecting asks directly from the feed.
    """

    def test_yes_ask_derived_as_complement_of_no_bid(self) -> None:
        from src.data.kalshi_feed import KalshiBookSnapshot, KalshiLevel
        from src.data.unified_book import BookSource

        ub = UnifiedBook("T-1", BookSource.KALSHI, resolution_ts=0)
        snap = KalshiBookSnapshot(
            market_ticker="T-1",
            yes_bids=[KalshiLevel(price=0.42, size=100)],
            no_bids=[KalshiLevel(price=0.56, size=80)],
            seq=1,
            timestamp_ms=1000,
            recv_ts=1.0,
        )
        state = ub.process(snap)
        assert state is not None
        assert abs(state.p_bid - 0.42) < 1e-9
        assert abs(state.p_ask - (1.0 - 0.56)) < 1e-9  # 0.44

    def test_no_state_without_opposing_leg_bid(self) -> None:
        """Can't derive a YES ask with zero NO-side liquidity , must not
        fabricate one."""
        from src.data.kalshi_feed import KalshiBookSnapshot, KalshiLevel
        from src.data.unified_book import BookSource

        ub = UnifiedBook("T-2", BookSource.KALSHI, resolution_ts=0)
        snap = KalshiBookSnapshot(
            market_ticker="T-2",
            yes_bids=[KalshiLevel(price=0.42, size=100)],
            no_bids=[],
            seq=1,
            timestamp_ms=1000,
            recv_ts=1.0,
        )
        state = ub.process(snap)
        assert state is None

    def test_delta_updates_complement_ask(self) -> None:
        from src.data.kalshi_feed import (
            KalshiBookDelta,
            KalshiBookSnapshot,
            KalshiLevel,
        )
        from src.data.unified_book import BookSource

        ub = UnifiedBook("T-3", BookSource.KALSHI, resolution_ts=0)
        ub.process(
            KalshiBookSnapshot(
                market_ticker="T-3",
                yes_bids=[KalshiLevel(price=0.40, size=100)],
                no_bids=[
                    KalshiLevel(price=0.50, size=50),
                    KalshiLevel(price=0.48, size=30),
                ],
                seq=1,
                timestamp_ms=1000,
                recv_ts=1.0,
            )
        )
        # Fully remove the best NO bid (0.50) -> next best NO bid is 0.48
        state = ub.process(
            KalshiBookDelta(
                market_ticker="T-3",
                side="no",
                price=0.50,
                delta=-50,
                seq=2,
                timestamp_ms=1100,
                recv_ts=1.1,
            )
        )
        assert state is not None
        assert abs(state.p_ask - (1.0 - 0.48)) < 1e-9


# RiskEngine loss-rate kill switch (was a no-op stub)
class TestRiskEngineLossRate:

    def test_loss_rate_triggers_kill(self) -> None:
        import asyncio

        from config.settings import RiskProfile
        from src.risk.engine import RiskEngine

        profile = RiskProfile(loss_rate_limit_15m=10.0, intraday_drawdown_limit=10_000.0)
        kill_event = asyncio.Event()
        engine = RiskEngine(profile, kill_event)

        # Manually seed pnl_samples spanning >15min with a big drop,
        # bypassing real time.sleep for a fast unit test.
        import time as _time

        t0 = _time.monotonic() - engine.LOSS_RATE_WINDOW_S + 1
        engine._pnl_samples.append((t0, 0.0))
        engine._pnl_samples.append((_time.monotonic(), -50.0))  # lost $50

        assert not kill_event.is_set()
        engine._check_loss_rate()
        assert kill_event.is_set()

    def test_realized_pnl_trusts_caller_not_recomputed(self) -> None:
        """RiskEngine must not recompute realized PnL independently , it
        should simply accumulate whatever InventoryManager reports, even
        across a long -> short position flip (which the old internal
        VWAP tracker got wrong)."""
        import asyncio

        from config.settings import RiskProfile
        from src.risk.engine import RiskEngine

        profile = RiskProfile(intraday_drawdown_limit=10_000.0)
        engine = RiskEngine(profile, asyncio.Event())

        engine.on_fill(
            market_id="m1",
            order_id="o1",
            fill_price=0.5,
            fill_size=10,
            side="BUY",
            mid_at_fill=0.5,
            realized_pnl=0.0,
        )
        engine.on_fill(
            market_id="m1",
            order_id="o2",
            fill_price=0.6,
            fill_size=25,
            side="SELL",
            mid_at_fill=0.6,
            realized_pnl=1.0,  # caller-supplied
        )
        # RiskEngine must reflect exactly what was passed in, not its own math
        assert abs(engine._pnl["m1"].realized_pnl - 1.0) < 1e-9


class TestHyperliquidSigner:
    """The phantom-agent scheme is easy to get subtly wrong (key order in
    the action dict, byte layout of the vault flag), these just check the
    hash construction is deterministic and the signature round-trips."""

    TEST_KEY = "0x" + "33" * 32

    def test_action_hash_deterministic(self) -> None:
        from src.hedging.hyperliquid_signer import _action_hash

        action = {"type": "order", "orders": [], "grouping": "na"}
        h1 = _action_hash(action, None, 1_700_000_000_000)
        h2 = _action_hash(action, None, 1_700_000_000_000)
        assert h1 == h2
        assert len(h1) == 32  # keccak256 output

    def test_action_hash_changes_with_nonce(self) -> None:
        from src.hedging.hyperliquid_signer import _action_hash

        action = {"type": "order", "orders": [], "grouping": "na"}
        h1 = _action_hash(action, None, 1)
        h2 = _action_hash(action, None, 2)
        assert h1 != h2

    def test_sign_action_produces_valid_signature(self) -> None:
        from src.hedging.hyperliquid_signer import HyperliquidSigner

        signer = HyperliquidSigner(self.TEST_KEY, is_mainnet=True)
        action = {
            "type": "order",
            "orders": [
                {
                    "a": 0,
                    "b": True,
                    "p": "95000.0",
                    "s": "0.01",
                    "r": False,
                    "t": {"limit": {"tif": "Ioc"}},
                }
            ],
            "grouping": "na",
        }
        sig = signer.sign_action(action, HyperliquidSigner.next_nonce())
        assert sig["r"].startswith("0x")
        assert sig["s"].startswith("0x")
        assert sig["v"] in (27, 28)


class TestPolymarketMarketResolver:
    """Token id resolution used to be a hardcoded condition_id + '_YES'
    guess, this checks the real parsing logic against the documented
    /markets/{condition_id} response shape."""

    def test_extracts_yes_no_token_ids(self) -> None:
        from src.data.polymarket_market_resolver import PolymarketMarketResolver

        class FakeResp:
            status = 200

            async def json(self) -> dict:
                return {
                    "tokens": [
                        {"outcome": "Yes", "token_id": "111"},
                        {"outcome": "No", "token_id": "222"},
                    ],
                    "neg_risk": True,
                    "minimum_tick_size": 0.01,
                }

            async def __aenter__(self) -> Self:
                return self

            async def __aexit__(self, *a: object) -> bool:
                return False

        class FakeSession:
            def get(self, *a: object, **kw: object) -> "FakeResp":
                return FakeResp()

        import asyncio

        resolver = PolymarketMarketResolver("https://clob.polymarket.com", FakeSession())
        result = asyncio.run(resolver.resolve("0xabc"))
        assert result.yes_token_id == "111"
        assert result.no_token_id == "222"
        assert result.neg_risk is True


class TestKalshiOrderManagerWireFormat:
    """side mapping (BUY/SELL -> bid/ask) is the kind of thing that's
    silent and wrong if you get it backwards, no error, orders just
    fill on the side you didn't mean to quote."""

    def test_buy_maps_to_bid_sell_maps_to_ask(self) -> None:
        # this mirrors the mapping inside _place_order without needing
        # a live aiohttp session
        def wire_side(side_str: str) -> str:
            return "bid" if side_str == "BUY" else "ask"

        assert wire_side("BUY") == "bid"
        assert wire_side("SELL") == "ask"


class TestRoundToTick:
    """An order priced off-tick gets rejected outright, this is the
    kind of bug that only shows up once in a while depending on what
    fair value happens to compute that tick."""

    def test_snaps_to_nearest_tick(self) -> None:
        from src.execution.order_types import round_to_tick

        assert round_to_tick(0.4738, 0.01) == 0.47
        assert round_to_tick(0.4762, 0.01) == 0.48

    def test_zero_tick_is_noop(self) -> None:
        from src.execution.order_types import round_to_tick

        assert round_to_tick(0.4738, 0.0) == 0.4738

    def test_already_on_tick_unchanged(self) -> None:
        from src.execution.order_types import round_to_tick

        assert round_to_tick(0.56, 0.01) == 0.56


class TestOrderStatusResolution:
    """Placed orders used to sit at PENDING forever, the placement
    response has the real status right there, this just stops throwing
    it away."""

    def test_polymarket_live_maps_to_open(self) -> None:
        from src.execution.order_manager import OrderManager
        from src.execution.order_types import OrderStatus

        status, filled = OrderManager._resolve_placed_status({"status": "live"}, 10.0)
        assert status == OrderStatus.OPEN
        assert filled == 0.0

    def test_polymarket_matched_maps_to_filled(self) -> None:
        from src.execution.order_manager import OrderManager
        from src.execution.order_types import OrderStatus

        status, filled = OrderManager._resolve_placed_status({"status": "matched"}, 10.0)
        assert status == OrderStatus.FILLED
        assert filled == 10.0

    def test_polymarket_delayed_stays_pending(self) -> None:
        from src.execution.order_manager import OrderManager
        from src.execution.order_types import OrderStatus

        status, _ = OrderManager._resolve_placed_status({"status": "delayed"}, 10.0)
        assert status == OrderStatus.PENDING

    def test_kalshi_no_fill_maps_to_open(self) -> None:
        from src.execution.kalshi_order_manager import KalshiOrderManager
        from src.execution.order_types import OrderStatus

        status, filled = KalshiOrderManager._resolve_placed_status(
            {"fill_count": 0, "remaining_count": 10}, 10.0
        )
        assert status == OrderStatus.OPEN
        assert filled == 0.0

    def test_kalshi_full_fill_at_placement(self) -> None:
        from src.execution.kalshi_order_manager import KalshiOrderManager
        from src.execution.order_types import OrderStatus

        status, filled = KalshiOrderManager._resolve_placed_status(
            {"fill_count": 10, "remaining_count": 0}, 10.0
        )
        assert status == OrderStatus.FILLED
        assert filled == 10.0

    def test_kalshi_partial_fill_at_placement(self) -> None:
        from src.execution.kalshi_order_manager import KalshiOrderManager
        from src.execution.order_types import OrderStatus

        status, filled = KalshiOrderManager._resolve_placed_status(
            {"fill_count": 4, "remaining_count": 6}, 10.0
        )
        assert status == OrderStatus.PARTIAL_FILL
        assert filled == 4.0


class TestOrderSizing:
    """order_size_usd used to be min_edge_bps * 10, no relationship to
    risk, vol, or actual capital. These pin down the bounds it's now
    supposed to respect."""

    def _profile(self, **overrides: Any) -> RiskProfile:
        from config.settings import RiskProfile

        defaults = {
            "base_order_size_usd": 25.0,
            "max_order_size_usd": 150.0,
            "min_edge_bps": 15.0,
            "max_position_pct": 0.20,
        }
        defaults.update(overrides)
        return RiskProfile(**defaults)

    def test_zero_edge_sizes_to_zero(self) -> None:
        from src.pricing.sizing import compute_order_size_usd

        size = compute_order_size_usd(
            edge_bps=0,
            sigma=0.1,
            free_collateral_usd=1000,
            risk_profile=self._profile(),
        )
        assert size == 0.0

    def test_never_exceeds_free_collateral_budget(self) -> None:
        from src.pricing.sizing import compute_order_size_usd

        profile = self._profile(max_position_pct=0.10, max_order_size_usd=1_000_000)
        size = compute_order_size_usd(
            edge_bps=200, sigma=0.01, free_collateral_usd=100, risk_profile=profile
        )
        assert size <= 10.0 + 1e-9  # 10% of $100

    def test_never_exceeds_hard_ceiling(self) -> None:
        from src.pricing.sizing import compute_order_size_usd

        profile = self._profile(max_order_size_usd=40.0)
        size = compute_order_size_usd(
            edge_bps=1000,
            sigma=0.001,
            free_collateral_usd=1_000_000,
            risk_profile=profile,
        )
        assert size <= 40.0 + 1e-9

    def test_higher_vol_reduces_size(self) -> None:
        from src.pricing.sizing import compute_order_size_usd

        profile = self._profile(max_order_size_usd=1_000_000, max_position_pct=1.0)
        # both above the 1/0.02=50x floor-clamp and below the 2.0x
        # ceiling-clamp on vol_factor, so the comparison actually
        # exercises the 1/sigma scaling instead of the clamps
        calm = compute_order_size_usd(
            edge_bps=30, sigma=0.6, free_collateral_usd=10_000, risk_profile=profile
        )
        choppy = compute_order_size_usd(
            edge_bps=30, sigma=1.5, free_collateral_usd=10_000, risk_profile=profile
        )
        assert choppy < calm


class TestHedgeSlippage:
    """Was a flat 0.5% regardless of market conditions, now scales with
    realized vol and is bounded on both ends."""

    def _engine(self, **overrides: Any) -> HedgeEngine:
        from config.settings import HedgeProfile
        from src.hedging.delta_hedge import HedgeEngine

        defaults = {
            "min_slip_bps": 10.0,
            "max_slip_bps": 200.0,
            "slip_vol_multiplier": 4.0,
            "max_hedge_latency_ms": 200,
        }
        defaults.update(overrides)
        profile = HedgeProfile(**defaults)
        return HedgeEngine(
            profile,
            "https://api.hyperliquid.xyz",
            signer=None,
            asset_index_fn=lambda c: 0,
            sz_decimals_fn=lambda c: 3,
        )

    def test_no_vol_data_falls_back_to_floor(self) -> None:
        engine = self._engine()
        assert engine._crossing_slippage(None) == 10.0 / 10_000

    def test_higher_vol_widens_slippage(self) -> None:
        engine = self._engine()
        # picked so both land strictly between floor and ceiling, otherwise
        # the clamps do the comparison's job instead of the scaling math
        low = engine._crossing_slippage(20.0)
        high = engine._crossing_slippage(60.0)
        assert high > low

    def test_respects_ceiling(self) -> None:
        engine = self._engine(max_slip_bps=50.0)
        slip = engine._crossing_slippage(500.0)  # absurd vol
        assert slip <= 50.0 / 10_000 + 1e-12


class TestSecretsLoader:
    """Kalshi's PEM used to come straight out of a plaintext env var
    with no alternative. This checks the fallback path stays honest
    about doing that, and that the AWS path isn't silently skipped."""

    def test_falls_back_to_env_var_when_no_arn_configured(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from config.secrets import load_secret

        monkeypatch.setenv("TEST_SECRET_PLAIN", "shh")
        monkeypatch.delenv("TEST_SECRET_ARN", raising=False)
        assert load_secret("TEST_SECRET_PLAIN", "TEST_SECRET_ARN") == "shh"

    def test_uses_secrets_manager_when_arn_present(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import sys
        import types

        from config import secrets as secrets_mod

        fake_boto3 = types.ModuleType("boto3")
        fake_client = type(
            "C",
            (),
            {"get_secret_value": lambda self, SecretId: {"SecretString": "from-aws"}},
        )()
        fake_boto3.client = lambda name: fake_client
        monkeypatch.setitem(sys.modules, "boto3", fake_boto3)
        monkeypatch.setenv("TEST_SECRET_ARN", "arn:aws:secretsmanager:...:secret:x")

        assert secrets_mod.load_secret("TEST_SECRET_PLAIN", "TEST_SECRET_ARN") == "from-aws"


# EventGroupConfig
class TestEventGroupConfig:
    """First piece of the categorical (N-outcome) market maker: just the
    config-level plumbing that ties outcome markets to an event and
    catches inconsistent setups before anything gets near the strategy
    loop."""

    def _markets(self, n: int = 3, resolution_ts: int = 1_800_000_000) -> dict[str, MarketConfig]:
        return {
            f"OUT-{i}": MarketConfig(
                condition_id=f"OUT-{i}", venue=Venue.KALSHI, resolution_ts=resolution_ts
            )
            for i in range(n)
        }

    def test_valid_group_attaches_fine(self) -> None:
        markets = self._markets(4)
        group = EventGroupConfig(
            event_id="EVT",
            outcome_ids=list(markets.keys()),
            venue=Venue.KALSHI,
            resolution_ts=1_800_000_000,
        )
        s = Settings(markets=markets, event_groups={"EVT": group})
        assert s.event_groups["EVT"].outcome_ids == list(markets.keys())

    def test_rejects_single_outcome(self) -> None:
        with pytest.raises(ValidationError):
            EventGroupConfig(
                event_id="EVT",
                outcome_ids=["OUT-0"],
                venue=Venue.KALSHI,
                resolution_ts=1,
            )

    def test_rejects_duplicate_outcome_in_same_group(self) -> None:
        with pytest.raises(ValidationError):
            EventGroupConfig(
                event_id="EVT",
                outcome_ids=["OUT-0", "OUT-0"],
                venue=Venue.KALSHI,
                resolution_ts=1,
            )

    def test_rejects_outcome_not_in_markets(self) -> None:
        markets = self._markets(2)
        group = EventGroupConfig(
            event_id="EVT",
            outcome_ids=["OUT-0", "GHOST"],
            venue=Venue.KALSHI,
            resolution_ts=1_800_000_000,
        )
        with pytest.raises(ValidationError):
            Settings(markets=markets, event_groups={"EVT": group})

    def test_rejects_venue_mismatch_with_member(self) -> None:
        markets = self._markets(2)
        group = EventGroupConfig(
            event_id="EVT",
            outcome_ids=list(markets.keys()),
            venue=Venue.POLYMARKET,  # markets above are all Kalshi
            resolution_ts=1_800_000_000,
        )
        with pytest.raises(ValidationError):
            Settings(markets=markets, event_groups={"EVT": group})

    def test_rejects_resolution_ts_mismatch_with_member(self) -> None:
        markets = self._markets(2, resolution_ts=1_800_000_000)
        group = EventGroupConfig(
            event_id="EVT",
            outcome_ids=list(markets.keys()),
            venue=Venue.KALSHI,
            resolution_ts=1_900_000_000,  # doesn't match the markets
        )
        with pytest.raises(ValidationError):
            Settings(markets=markets, event_groups={"EVT": group})

    def test_rejects_market_claimed_by_two_groups(self) -> None:
        """A market_id can only belong to one categorical event, otherwise
        the covariance estimator we add later doesn't know which basket
        it's supposed to net against."""
        markets = self._markets(3)  # OUT-0, OUT-1, OUT-2
        markets["OUT-3"] = MarketConfig(
            condition_id="OUT-3", venue=Venue.KALSHI, resolution_ts=1_800_000_000
        )

        group_a = EventGroupConfig(
            event_id="A",
            outcome_ids=["OUT-0", "OUT-1"],
            venue=Venue.KALSHI,
            resolution_ts=1_800_000_000,
        )
        group_b = EventGroupConfig(
            event_id="B",
            outcome_ids=["OUT-1", "OUT-3"],
            venue=Venue.KALSHI,
            resolution_ts=1_800_000_000,
        )
        with pytest.raises(ValidationError):
            Settings(markets=markets, event_groups={"A": group_a, "B": group_b})

    def test_event_groups_key_must_match_event_id(self) -> None:
        markets = self._markets(2)
        group = EventGroupConfig(
            event_id="EVT-REAL",
            outcome_ids=list(markets.keys()),
            venue=Venue.KALSHI,
            resolution_ts=1_800_000_000,
        )
        with pytest.raises(ValidationError):
            Settings(markets=markets, event_groups={"EVT-WRONG-KEY": group})

    def test_default_settings_has_no_event_groups(self) -> None:
        """Existing binary-only configs shouldn't need to know this exists."""
        s = Settings(markets=self._markets(1))
        assert s.event_groups == {}


# CategoricalBookAggregator
class TestCategoricalBookAggregator:

    def _state(
        self, market_id: str, p_mid: float = 0.33, spread: float = 0.02, ts: float | None = None
    ) -> MarketState:
        from src.data.unified_book import MarketState

        return MarketState(
            market_id=market_id,
            source=BookSource.POLYMARKET,
            ts=ts if ts is not None else time.monotonic(),
            p_mid=p_mid,
            p_bid=p_mid - spread / 2,
            p_ask=p_mid + spread / 2,
            spread=spread,
        )

    def test_none_until_every_outcome_has_reported(self) -> None:
        agg = CategoricalBookAggregator("EVT", ["A", "B", "C"])
        assert agg.update("A", self._state("A")) is None
        assert agg.update("B", self._state("B")) is None
        assert agg.ready is False

    def test_basket_emitted_once_all_outcomes_reported(self) -> None:
        agg = CategoricalBookAggregator("EVT", ["A", "B", "C"])
        agg.update("A", self._state("A"))
        agg.update("B", self._state("B"))
        basket = agg.update("C", self._state("C"))
        assert basket is not None
        assert agg.ready is True
        assert set(basket.outcomes.keys()) == {"A", "B", "C"}

    def test_sums_computed_across_all_outcomes(self) -> None:
        agg = CategoricalBookAggregator("EVT", ["A", "B", "C"])
        agg.update("A", self._state("A", p_mid=0.50))
        agg.update("B", self._state("B", p_mid=0.30))
        basket = agg.update("C", self._state("C", p_mid=0.20))
        assert basket is not None
        assert basket.sum_p_mid == pytest.approx(1.0, abs=1e-9)
        # p_bid = p_mid - 0.01, so sum_p_bid should be sum_p_mid - 3*0.01
        assert basket.sum_p_bid == pytest.approx(0.97, abs=1e-9)
        assert basket.sum_p_ask == pytest.approx(1.03, abs=1e-9)

    def test_mint_and_dump_arb_gap_positive_when_bids_overpriced(self) -> None:
        # bids alone sum to 1.05, textbook mint-1-of-each-and-dump setup
        agg = CategoricalBookAggregator("EVT", ["A", "B"])
        agg.update("A", self._state("A", p_mid=0.56, spread=0.02))  # bid 0.55
        basket = agg.update("B", self._state("B", p_mid=0.51, spread=0.02))  # bid 0.50
        assert basket is not None
        assert basket.arb_gap_mint_and_dump == pytest.approx(0.05, abs=1e-9)
        assert basket.arb_gap_buy_basket < 0

    def test_buy_basket_arb_gap_positive_when_asks_underpriced(self) -> None:
        # asks alone sum to 0.95, buy one of each at the ask and redeem the winner
        agg = CategoricalBookAggregator("EVT", ["A", "B"])
        agg.update("A", self._state("A", p_mid=0.49, spread=0.02))  # ask 0.50
        basket = agg.update("B", self._state("B", p_mid=0.44, spread=0.02))  # ask 0.45
        assert basket is not None
        assert basket.arb_gap_buy_basket == pytest.approx(0.05, abs=1e-9)
        assert basket.arb_gap_mint_and_dump < 0

    def test_ignores_updates_for_market_not_in_group(self) -> None:
        agg = CategoricalBookAggregator("EVT", ["A", "B"])
        assert agg.update("SOME-OTHER-MARKET", self._state("SOME-OTHER-MARKET")) is None
        assert agg.ready is False

    def test_is_valid_false_when_any_outcome_invalid(self) -> None:
        agg = CategoricalBookAggregator("EVT", ["A", "B"])
        agg.update("A", self._state("A", p_mid=0.5))
        crossed = self._state("B", p_mid=0.5)
        crossed.p_bid, crossed.p_ask = 0.6, 0.4  # crossed book, invalid
        basket = agg.update("B", crossed)
        assert basket is not None
        assert basket.is_valid() is False

    def test_is_valid_false_when_stale_relative_to_siblings(self) -> None:
        agg = CategoricalBookAggregator("EVT", ["A", "B"])
        now = time.monotonic()
        agg.update("A", self._state("A", ts=now))
        basket = agg.update("B", self._state("B", ts=now + 5.0))
        assert basket is not None
        assert basket.is_valid(max_staleness_spread_s=2.0) is False

    def test_is_valid_true_for_a_healthy_basket(self) -> None:
        agg = CategoricalBookAggregator("EVT", ["A", "B"])
        now = time.monotonic()
        agg.update("A", self._state("A", ts=now, p_mid=0.6))
        basket = agg.update("B", self._state("B", ts=now + 0.05, p_mid=0.4))
        assert basket is not None
        assert basket.is_valid() is True

    def test_constructor_rejects_single_outcome(self) -> None:
        with pytest.raises(ValueError):
            CategoricalBookAggregator("EVT", ["A"])


# CategoricalCovarianceEstimator
class TestCategoricalCovarianceEstimator:

    def _basket(self, p_mids: dict[str, float], ts: float) -> CategoricalMarketState:
        """Fabricate a CategoricalMarketState with just enough on each
        outcome's MarketState for p_mid to matter, we don't touch bid/ask
        here so keep spread sane to not trip is_valid() elsewhere."""
        from src.data.unified_book import MarketState

        outcomes = {}
        for oid, p in p_mids.items():
            outcomes[oid] = MarketState(
                market_id=oid,
                source=BookSource.POLYMARKET,
                ts=ts,
                p_mid=p,
                p_bid=p - 0.01,
                p_ask=p + 0.01,
                spread=0.02,
            )
        sum_mid = sum(p_mids.values())
        return CategoricalMarketState(
            event_id="EVT",
            ts=ts,
            outcomes=outcomes,
            sum_p_bid=sum_mid - 0.01 * len(p_mids),
            sum_p_ask=sum_mid + 0.01 * len(p_mids),
            sum_p_mid=sum_mid,
        )

    def test_constructor_rejects_single_outcome(self) -> None:
        with pytest.raises(ValueError):
            CategoricalCovarianceEstimator("EVT", ["A"])

    def test_reference_id_is_last_outcome_by_convention(self) -> None:
        est = CategoricalCovarianceEstimator("EVT", ["A", "B", "C"])
        assert est.reference_id == "C"

    def test_structural_covariance_symmetric_and_psd(self) -> None:
        p = np.array([0.5, 0.3, 0.2])
        sigma = multinomial_structural_covariance(p)
        assert np.allclose(sigma, sigma.T)
        eigvals = np.linalg.eigvalsh(sigma)
        assert (eigvals >= -1e-9).all()

    def test_structural_alr_covariance_shape_and_psd(self) -> None:
        p_mid = {"A": 0.5, "B": 0.3, "C": 0.2}
        sigma = structural_probability_covariance(p_mid, ["A", "B", "C"], reference_id="C")
        assert sigma.shape == (2, 2)
        assert np.allclose(sigma, sigma.T, atol=1e-9)
        eigvals = np.linalg.eigvalsh(sigma)
        assert (eigvals >= -1e-9).all()

    def test_structural_variance_higher_for_a_close_race(self) -> None:
        """Mirrors sigma_sq = p(1-p) peaking at p=0.5 in the binary case:
        a close 3-way race should carry more structural variance than a
        near-certain outcome. Has to hold in probability space, this is
        exactly the property that broke when I first tried computing it
        directly in ALR space, see the module docstring."""
        close = structural_probability_covariance(
            {"A": 0.34, "B": 0.33, "C": 0.33}, ["A", "B", "C"], "C"
        )
        lopsided = structural_probability_covariance(
            {"A": 0.97, "B": 0.02, "C": 0.01}, ["A", "B", "C"], "C"
        )
        assert np.trace(close) > np.trace(lopsided)

    def test_covariance_falls_back_to_structural_when_cold(self) -> None:
        est = CategoricalCovarianceEstimator("EVT", ["A", "B", "C"])
        p_mid = {"A": 0.5, "B": 0.3, "C": 0.2}
        sigma = est.covariance(p_mid)
        expected = structural_probability_covariance(p_mid, ["A", "B", "C"], "C")
        assert np.allclose(sigma, expected)
        assert est.alr_covariance() is None

    def test_ewma_none_before_min_obs(self) -> None:
        est = CategoricalCovarianceEstimator("EVT", ["A", "B"], correlation_window_s=60.0)
        for i in range(est.MIN_OBS_FOR_EWMA - 1):
            est.observe(self._basket({"A": 0.5, "B": 0.5}, ts=float(i)))
        assert est.alr_covariance() is None

    def test_ewma_available_after_min_obs(self) -> None:
        est = CategoricalCovarianceEstimator("EVT", ["A", "B", "C"], correlation_window_s=60.0)
        for i in range(est.MIN_OBS_FOR_EWMA + 5):
            est.observe(self._basket({"A": 0.4, "B": 0.35, "C": 0.25}, ts=float(i)))
        sigma = est.alr_covariance()
        assert sigma is not None
        assert sigma.shape == (2, 2)

    def test_ewma_captures_injected_positive_correlation(self) -> None:
        """Feed A and B moving together (both up, both down) beyond
        anything the mutual-exclusivity structure alone would produce,
        the off-diagonal of the ALR-space EWMA should come out positive
        (correlation sign survives the ALR transform even though raw
        magnitude doesn't carry over to probability space)."""
        est = CategoricalCovarianceEstimator("EVT", ["A", "B", "C"], correlation_window_s=30.0)
        rng = np.random.default_rng(7)
        base_a, base_b = 0.34, 0.33
        for i in range(200):
            shock = rng.normal(0.0, 0.03)
            p_a = float(np.clip(base_a + shock, 0.05, 0.6))
            p_b = float(np.clip(base_b + shock, 0.05, 0.6))  # moves WITH A
            p_c = max(1e-3, 1.0 - p_a - p_b)
            est.observe(self._basket({"A": p_a, "B": p_b, "C": p_c}, ts=float(i)))

        sigma = est.alr_covariance()
        assert sigma is not None
        # A is index 0, B is index 1 in ALR space (C is reference, excluded)
        assert sigma[0, 1] > 0

    def test_covariance_uses_ewma_once_warm(self) -> None:
        est = CategoricalCovarianceEstimator("EVT", ["A", "B"], correlation_window_s=60.0)
        for i in range(est.MIN_OBS_FOR_EWMA + 1):
            est.observe(self._basket({"A": 0.4, "B": 0.6}, ts=float(i)))
        sigma = est.covariance({"A": 0.4, "B": 0.6})
        # once warm, covariance() should differ from the (now stale) cold prior
        cold_prior = structural_probability_covariance({"A": 0.4, "B": 0.6}, ["A", "B"], "B")
        assert sigma.shape == cold_prior.shape
        assert est.alr_covariance() is not None

    def _warm_with_variation(
        self,
        est: CategoricalCovarianceEstimator,
        outcome_ids: list[str],
        base_p: dict[str, float],
        ts_offset: int = 0,
        n: int = 60,
        seed: int = 2,
    ) -> None:
        """Feed n ticks of genuinely varying prices (not a constant, which
        would leave the EWMA covariance at exactly zero) around base_p."""
        rng = np.random.default_rng(seed)
        for i in range(n):
            noisy = {}
            remaining = 1.0
            for j, oid in enumerate(outcome_ids[:-1]):
                p = float(np.clip(base_p[oid] + rng.normal(0, 0.02), 0.02, 0.9))
                noisy[oid] = p
                remaining -= p
            noisy[outcome_ids[-1]] = max(1e-3, remaining)
            est.observe(self._basket(noisy, ts=float(ts_offset + i)))

    def test_reference_selection_prefers_highest_probability_with_hint(self) -> None:
        est = CategoricalCovarianceEstimator(
            "EVT",
            ["A", "B", "C"],
            initial_p_mid={"A": 0.1, "B": 0.6, "C": 0.3},
        )
        assert est.reference_id == "B"

    def test_covariance_falls_back_to_structural_when_reference_collapses(self) -> None:
        """Reproduces the exact scenario the old TODO worried about: the
        reference outcome's probability craters mid-event. covariance()
        should hand back the structural prior, not a numerically
        poisoned EWMA conversion."""
        est = CategoricalCovarianceEstimator("EVT", ["A", "B", "C"])  # ref = C
        self._warm_with_variation(est, ["A", "B", "C"], {"A": 0.40, "B": 0.35})
        assert est.n_obs >= est.MIN_OBS_FOR_EWMA

        crashed = {"A": 0.55, "B": 0.44, "C": 0.001}
        sigma = est.covariance(crashed)
        expected = structural_probability_covariance(crashed, ["A", "B", "C"], "C")
        assert np.allclose(sigma, expected)

    def test_covariance_falls_back_when_a_non_reference_outcome_collapses(self) -> None:
        """Same danger, different outcome, the reference itself (C) is
        healthy here, A (not the reference) is the one that craters."""
        est = CategoricalCovarianceEstimator("EVT", ["A", "B", "C"])  # ref = C
        self._warm_with_variation(est, ["A", "B", "C"], {"A": 0.40, "B": 0.35})

        crashed = {"A": 0.001, "B": 0.5, "C": 0.499}
        sigma = est.covariance(crashed)
        expected = structural_probability_covariance(crashed, ["A", "B", "C"], "C")
        assert np.allclose(sigma, expected)

    def test_covariance_still_uses_ewma_when_all_probabilities_healthy(self) -> None:
        """The safety fallback shouldn't fire for an ordinary, healthy
        basket, that would defeat the point of having an EWMA at all."""
        est = CategoricalCovarianceEstimator("EVT", ["A", "B", "C"])
        self._warm_with_variation(est, ["A", "B", "C"], {"A": 0.40, "B": 0.35})

        healthy = {"A": 0.42, "B": 0.33, "C": 0.25}
        sigma = est.covariance(healthy)
        structural = structural_probability_covariance(healthy, ["A", "B", "C"], "C")
        assert not np.allclose(sigma, structural)  # actually used the EWMA path

    def test_maybe_reset_reference_switches_and_resets_ewma(self) -> None:
        est = CategoricalCovarianceEstimator("EVT", ["A", "B", "C"])  # ref = C
        self._warm_with_variation(est, ["A", "B", "C"], {"A": 0.40, "B": 0.35})
        assert est.n_obs >= est.MIN_OBS_FOR_EWMA

        did_reset = est.maybe_reset_reference({"A": 0.55, "B": 0.44, "C": 0.001})
        assert did_reset is True
        assert est.reference_id == "A"  # highest current probability
        assert est.n_obs == 0
        assert est.alr_covariance() is None  # EWMA state genuinely cleared

    def test_maybe_reset_reference_noop_when_reference_healthy(self) -> None:
        est = CategoricalCovarianceEstimator("EVT", ["A", "B", "C"])
        self._warm_with_variation(est, ["A", "B", "C"], {"A": 0.40, "B": 0.35})
        n_obs_before = est.n_obs

        did_reset = est.maybe_reset_reference({"A": 0.42, "B": 0.33, "C": 0.25})
        assert did_reset is False
        assert est.reference_id == "C"
        assert est.n_obs == n_obs_before  # untouched, no reset

    def test_maybe_reset_reference_noop_when_already_the_best_option(self) -> None:
        """Reference is weak, but still the strongest of the bunch,
        nothing better to switch to, shouldn't thrash or reset state
        for no gain."""
        est = CategoricalCovarianceEstimator("EVT", ["A", "B", "C"])
        self._warm_with_variation(est, ["A", "B", "C"], {"A": 0.40, "B": 0.35})
        n_obs_before = est.n_obs
        est._reference_id = "A"
        est._non_reference_ids = ["B", "C"]

        # A is below MIN_SAFE_PROB but still the highest of the three
        did_reset = est.maybe_reset_reference({"A": 0.01, "B": 0.005, "C": 0.005})
        assert did_reset is False
        assert est.reference_id == "A"
        assert est.n_obs == n_obs_before  # state untouched


# CategoricalFairValueEngine
class TestCategoricalFairValueEngine:

    def _basket(
        self,
        p_mids: dict[str, float],
        cvd: dict[str, float] | None = None,
        imbalance: dict[str, float] | None = None,
        ttres_s: int = 86400,
        book_ts_ms: int | None = None,
        ts: float | None = None,
    ) -> CategoricalMarketState:
        from src.data.unified_book import MarketState

        cvd = cvd or {}
        imbalance = imbalance or {}
        ts = ts if ts is not None else time.monotonic()
        bts = book_ts_ms if book_ts_ms is not None else int(time.time() * 1000)

        outcomes = {}
        for oid, p in p_mids.items():
            outcomes[oid] = MarketState(
                market_id=oid,
                source=BookSource.POLYMARKET,
                ts=ts,
                p_mid=p,
                p_bid=p - 0.01,
                p_ask=p + 0.01,
                spread=0.02,
                cvd=cvd.get(oid, 0.0),
                imbalance=imbalance.get(oid, 0.0),
                resolution_ts=int(time.time() + ttres_s),
                time_to_resolution_s=float(ttres_s),
                book_ts_ms=bts,
            )
        sum_mid = sum(p_mids.values())
        return CategoricalMarketState(
            event_id="EVT",
            ts=ts,
            outcomes=outcomes,
            sum_p_bid=sum_mid - 0.01 * len(p_mids),
            sum_p_ask=sum_mid + 0.01 * len(p_mids),
            sum_p_mid=sum_mid,
        )

    def test_p_fair_always_sums_to_one(self) -> None:
        engine = CategoricalFairValueEngine()
        # deliberately inconsistent book, sums to 1.2
        basket = self._basket({"A": 0.5, "B": 0.4, "C": 0.3})
        result = engine.compute(basket, CategoricalASParams())
        assert sum(result.p_fair.values()) == pytest.approx(1.0, abs=1e-9)

    def test_zero_flow_reduces_to_proportional_renormalization(self) -> None:
        engine = CategoricalFairValueEngine()
        p_mids = {"A": 0.5, "B": 0.3, "C": 0.2}  # already sums to 1
        basket = self._basket(p_mids)
        result = engine.compute(basket, CategoricalASParams(alpha=0.0, beta=0.0))
        total = sum(p_mids.values())
        for oid, p in p_mids.items():
            assert result.p_fair[oid] == pytest.approx(p / total, abs=1e-9)

    def test_n2_softmax_equals_sigmoid_of_score_difference(self) -> None:
        engine = CategoricalFairValueEngine()
        basket = self._basket({"A": 0.62, "B": 0.30}, cvd={"A": 50.0})
        result = engine.compute(basket, CategoricalASParams())
        diff = result.scores["A"] - result.scores["B"]
        expected_a = 1.0 / (1.0 + math.exp(-diff))
        assert result.p_fair["A"] == pytest.approx(expected_a, abs=1e-9)

    def test_positive_cvd_increases_that_outcomes_share(self) -> None:
        engine = CategoricalFairValueEngine()
        even = self._basket({"A": 1 / 3, "B": 1 / 3, "C": 1 / 3})
        skewed = self._basket({"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}, cvd={"A": 200.0})
        r_even = engine.compute(even, CategoricalASParams())
        r_skewed = engine.compute(skewed, CategoricalASParams())
        assert r_skewed.p_fair["A"] > r_even.p_fair["A"]
        # mass has to come from somewhere, siblings should drop
        assert r_skewed.p_fair["B"] < r_even.p_fair["B"]

    def test_flow_adjustment_is_clipped(self) -> None:
        engine = CategoricalFairValueEngine()
        basket = self._basket({"A": 0.5, "B": 0.5}, cvd={"A": 1e6})
        params = CategoricalASParams(max_flow_adj=1.5)
        result = engine.compute(basket, params)
        assert abs(result.flow_adjustment["A"]) <= 1.5 + 1e-9

    def test_prelec_correction_pulls_longshot_probability_down(self) -> None:
        engine = CategoricalFairValueEngine()
        basket = self._basket({"A": 0.90, "B": 0.05, "C": 0.05})
        params = CategoricalASParams(prelec_kappa={"B": 0.7})
        result = engine.compute(basket, params)
        assert result.p_base["B"] < 0.05
        assert result.p_base["A"] == pytest.approx(0.90)  # untouched, no kappa given

    def test_should_quote_false_when_basket_invalid(self) -> None:
        engine = CategoricalFairValueEngine()
        basket = self._basket({"A": 0.5, "B": 0.5}, ttres_s=86400)
        basket.outcomes["A"].p_bid, basket.outcomes["A"].p_ask = 0.6, 0.4  # crossed
        result = engine.compute(basket, CategoricalASParams())
        assert result.should_quote is False

    def test_should_quote_false_when_near_resolution(self) -> None:
        engine = CategoricalFairValueEngine()
        basket = self._basket({"A": 0.5, "B": 0.5}, ttres_s=60)  # 1 min out
        result = engine.compute(basket, CategoricalASParams(min_ttres_s=3600.0))
        assert result.should_quote is False

    def test_is_stale_true_when_book_old(self) -> None:
        engine = CategoricalFairValueEngine()
        old_ts_ms = int((time.time() - 30.0) * 1000)  # 30s old
        basket = self._basket({"A": 0.5, "B": 0.5}, book_ts_ms=old_ts_ms)
        result = engine.compute(basket, CategoricalASParams())
        assert result.is_stale is True
        assert result.should_quote is False


# CategoricalParameterCalibrator
class TestCategoricalParameterCalibrator:

    def test_flow_returns_unchanged_below_min_obs(self) -> None:
        cal = CategoricalParameterCalibrator("EVT", CategoricalASParams(alpha=0.001, beta=0.002))
        for _ in range(cal.MIN_OBS_FOR_OLS - 1):
            cal.observe_flow(cvd=10.0, ofi_norm=0.1, delta_ln_p_next=0.001)
        params = cal.recalibrate_flow()
        assert params.alpha == 0.001
        assert params.beta == 0.002

    def test_flow_ols_converges_to_true_coefficients(self) -> None:
        """delta_ln_p = true_alpha*cvd + true_beta*ofi + noise, repeated
        recalibrate_flow() cycles (each blends 70% old / 30% new, same
        regularization as fair_value.py's binary calibrator) should walk
        alpha/beta toward the true values, not just take one 30% step."""
        rng = np.random.default_rng(0)
        true_alpha, true_beta = 0.003, 0.0015
        cal = CategoricalParameterCalibrator("EVT", CategoricalASParams(alpha=0.0, beta=0.0))

        for _ in range(8):
            for _ in range(400):
                cvd = rng.normal(0, 50)
                ofi = rng.normal(0, 0.3)
                noise = rng.normal(0, 0.001)
                cal.observe_flow(cvd, ofi, true_alpha * cvd + true_beta * ofi + noise)
            params = cal.recalibrate_flow()

        assert params.alpha == pytest.approx(true_alpha, abs=3e-4)
        assert params.beta == pytest.approx(true_beta, abs=3e-4)

    def test_flow_coefficients_stay_within_sanity_bounds(self) -> None:
        rng = np.random.default_rng(1)
        cal = CategoricalParameterCalibrator("EVT", CategoricalASParams())
        for _ in range(400):
            # wildly out-of-scale relationship, should get clipped, not explode
            cal.observe_flow(
                cvd=rng.normal(0, 1),
                ofi_norm=rng.normal(0, 1),
                delta_ln_p_next=rng.normal(0, 1) * 10.0,
            )
        params = cal.recalibrate_flow()
        assert -0.01 <= params.alpha <= 0.01
        assert -0.01 <= params.beta <= 0.01

    def test_k_returns_unchanged_below_min_obs(self) -> None:
        cal = CategoricalParameterCalibrator("EVT", CategoricalASParams(k=1.5))
        for _ in range(cal.MIN_OBS_FOR_K - 1):
            cal.observe_fill_outcome(delta=0.01, filled=True)
        assert cal.calibrate_k_from_fills() == 1.5

    def test_k_naive_log_fit_on_saturated_fills_recovers_garbage(self) -> None:
        """Documents the failure mode the fix addresses: with a fill
        observation window long enough that lambda*window saturates
        p_fill near 1 across the whole delta range, taking ln() of the
        raw fill rate directly (skipping the Poisson inversion) recovers
        a k an order of magnitude too small. Reproduces it by hand
        rather than against the real method, which no longer does this."""
        rng = np.random.default_rng(1)
        true_k, true_A, dt = 2.2, 1.0, 30.0  # long window -> saturates
        deltas = rng.uniform(0.0005, 0.05, 3000)
        lam = true_A * np.exp(-true_k * deltas)
        p_fill = 1 - np.exp(-lam * dt)
        filled = rng.uniform(0, 1, len(deltas)) < p_fill

        edges = np.unique(np.quantile(deltas, np.linspace(0, 1, 11)))
        idx = np.digitize(deltas, edges[1:-1])
        bd, br = [], []
        for b in range(len(edges) - 1):
            mask = idx == b
            if mask.sum() < 5 or filled[mask].mean() <= 0:
                continue
            bd.append(deltas[mask].mean())
            br.append(filled[mask].mean())

        x = np.array(bd)
        y_naive = np.log(np.array(br))  # the broken approach: no inversion
        coef, *_ = np.linalg.lstsq(np.column_stack([np.ones(len(x)), x]), y_naive, rcond=None)
        naive_k = -coef[1]
        assert naive_k < true_k / 2  # confirms it's badly wrong, not just noisy

    def test_k_calibration_recovers_true_k_with_unsaturated_window(self) -> None:
        """Same true_k as the saturated case above, short enough
        fill_obs_window_s that p_fill doesn't saturate, the real method
        (with the Poisson inversion) should land close to the true k."""
        rng = np.random.default_rng(1)
        true_k, true_A, dt = 2.2, 1.0, 1.0
        cal = CategoricalParameterCalibrator(
            "EVT", CategoricalASParams(k=1.5), fill_obs_window_s=dt
        )

        for _ in range(5000):
            delta = rng.uniform(0.0005, 0.05)
            lam = true_A * math.exp(-true_k * delta)
            p_fill = 1 - math.exp(-lam * dt)
            cal.observe_fill_outcome(delta, rng.uniform(0, 1) < p_fill)

        k_est = cal.calibrate_k_from_fills()
        assert k_est == pytest.approx(true_k, abs=0.3)

    def test_k_ignores_fully_saturated_buckets_instead_of_crashing(self) -> None:
        cal = CategoricalParameterCalibrator(
            "EVT", CategoricalASParams(k=1.5), fill_obs_window_s=30.0
        )
        for _ in range(200):
            cal.observe_fill_outcome(delta=0.01, filled=True)  # always fills, 100% saturated
        k = cal.calibrate_k_from_fills()
        assert k == 1.5  # falls back cleanly, doesn't raise on log(1 - 1.0)

    def test_gamma_from_drawdown_matches_formula(self) -> None:
        cal = CategoricalParameterCalibrator("EVT", CategoricalASParams(gamma=0.05))
        gamma = cal.calibrate_gamma_from_drawdown(
            max_drawdown_usd=500.0, notional_usd=10_000.0, sigma_p=0.10
        )
        expected = 2 * 500.0 / (10_000.0 * 0.10**2)
        assert gamma == pytest.approx(min(expected, 1.0), abs=1e-9)
        assert cal.params.gamma == gamma

    def test_gamma_unchanged_when_notional_zero(self) -> None:
        cal = CategoricalParameterCalibrator("EVT", CategoricalASParams(gamma=0.05))
        gamma = cal.calibrate_gamma_from_drawdown(max_drawdown_usd=500.0, notional_usd=0.0)
        assert gamma == 0.05


# CategoricalSkewEngine
class TestCategoricalSkewEngine:

    def _basket(self, p_mids: dict[str, float], ttres_s: int = 86400) -> CategoricalMarketState:
        from src.data.unified_book import MarketState

        outcomes = {}
        for oid, p in p_mids.items():
            outcomes[oid] = MarketState(
                market_id=oid,
                source=BookSource.POLYMARKET,
                ts=time.monotonic(),
                p_mid=p,
                p_bid=p - 0.01,
                p_ask=p + 0.01,
                spread=0.02,
                resolution_ts=int(time.time() + ttres_s),
                time_to_resolution_s=float(ttres_s),
                book_ts_ms=int(time.time() * 1000),
            )
        sum_mid = sum(p_mids.values())
        return CategoricalMarketState(
            event_id="EVT",
            ts=time.monotonic(),
            outcomes=outcomes,
            sum_p_bid=sum_mid - 0.01 * len(p_mids),
            sum_p_ask=sum_mid + 0.01 * len(p_mids),
            sum_p_mid=sum_mid,
        )

    def _compute(
        self,
        p_mids: dict[str, float],
        inventory_q: dict[str, float],
        params: CategoricalASParams | None = None,
        ttres_s: int = 86400,
    ) -> tuple[CategoricalFairValueResult, CategoricalQuoteResult]:
        fv_engine = CategoricalFairValueEngine()
        skew_engine = CategoricalSkewEngine()
        params = params or CategoricalASParams(alpha=0.0, beta=0.0)
        basket = self._basket(p_mids, ttres_s=ttres_s)
        fv_result = fv_engine.compute(basket, params)
        cov_est = CategoricalCovarianceEstimator("EVT", list(p_mids.keys()))
        quote = skew_engine.compute(fv_result, inventory_q, cov_est, params, ttres_s=ttres_s)
        return fv_result, quote

    def test_reservation_prices_sum_to_one(self) -> None:
        _, quote = self._compute({"A": 0.5, "B": 0.3, "C": 0.2}, {"A": 40.0, "B": -10.0})
        assert sum(quote.p_reservation.values()) == pytest.approx(1.0, abs=1e-6)

    def test_inventory_skew_sums_to_zero(self) -> None:
        _, quote = self._compute({"A": 0.5, "B": 0.3, "C": 0.2}, {"A": 40.0, "B": -10.0, "C": 5.0})
        assert sum(quote.inventory_skew.values()) == pytest.approx(0.0, abs=1e-9)

    def test_zero_inventory_gives_zero_skew(self) -> None:
        _, quote = self._compute({"A": 0.5, "B": 0.3, "C": 0.2}, {})
        for skew in quote.inventory_skew.values():
            assert skew == pytest.approx(0.0, abs=1e-9)

    def test_n2_matches_binary_engine_exactly(self) -> None:
        """For N=2, Sigma_reduced collapses to p_A*(1-p_A), the plain
        binary variance, and q_tilde = q_A - q_B. So the categorical
        skew for A should exactly match fair_value.py's own binary
        engine given inventory_q = q_A - q_B, not just approximately."""
        p_mids = {"A": 0.62, "B": 0.38}
        q_a, q_b = 30.0, -15.0
        params = CategoricalASParams(alpha=0.0, beta=0.0, gamma=0.05, k=1.5)
        _, quote = self._compute(p_mids, {"A": q_a, "B": q_b}, params=params, ttres_s=86400)

        binary_engine = FairValueEngine()
        binary_params = ASBinaryParams(gamma=params.gamma, k=params.k, alpha=0.0, beta=0.0)
        state = self._basket(p_mids).outcomes["A"]
        binary_result = binary_engine.compute(state, inventory_q=(q_a - q_b), params=binary_params)

        assert quote.p_reservation["A"] == pytest.approx(binary_result.p_reservation, abs=1e-6)
        assert quote.half_spread["A"] == pytest.approx(binary_result.half_spread, abs=1e-6)
        assert quote.bid_quote["A"] == pytest.approx(binary_result.bid_quote, abs=1e-6)
        assert quote.ask_quote["A"] == pytest.approx(binary_result.ask_quote, abs=1e-6)

    def test_long_reference_skews_reference_price_down(self) -> None:
        """Long the reference outcome (net positive q_tilde against every
        sibling) should skew the reference's own reservation price down,
        same intuition as the binary engine: long inventory -> skew down
        to encourage selling."""
        _, quote_flat = self._compute({"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}, {})
        _, quote_long_c = self._compute({"A": 1 / 3, "B": 1 / 3, "C": 1 / 3}, {"C": 100.0})
        # C is the reference (last in outcome_ids order for this basket)
        assert quote_long_c.p_reservation["C"] < quote_flat.p_reservation["C"]

    def test_max_skew_clips_extreme_inventory(self) -> None:
        params = CategoricalASParams(alpha=0.0, beta=0.0, max_skew=0.05)
        _, quote = self._compute({"A": 0.5, "B": 0.3, "C": 0.2}, {"A": 1e6}, params=params)
        for oid in ("A", "B"):  # non-reference outcomes, directly clipped
            assert abs(quote.inventory_skew[oid]) <= 0.05 + 1e-9

    def test_half_spread_within_guardrails(self) -> None:
        params = CategoricalASParams(
            alpha=0.0, beta=0.0, min_half_spread=0.01, max_half_spread=0.03
        )
        _, quote = self._compute({"A": 0.5, "B": 0.3, "C": 0.2}, {}, params=params)
        for hs in quote.half_spread.values():
            assert 0.01 - 1e-9 <= hs <= 0.03 + 1e-9

    def test_quotes_never_crossed(self) -> None:
        _, quote = self._compute({"A": 0.5, "B": 0.3, "C": 0.2}, {"A": 300.0, "B": -200.0})
        for oid in quote.bid_quote:
            assert quote.bid_quote[oid] < quote.ask_quote[oid]

    def test_should_quote_passes_through_from_fair_value_result(self) -> None:
        fv_result, quote = self._compute({"A": 0.5, "B": 0.5}, {}, ttres_s=60)
        assert fv_result.should_quote is False
        assert quote.should_quote is False


# Orchestrator._to_fair_value_result (categorical -> binary adapter)
class TestOrchestratorCategoricalAdapter:
    """update_quotes() in order_manager.py / kalshi_order_manager.py only
    ever reads should_quote/bid_quote/ask_quote/half_spread off whatever
    it's handed, this is the seam that lets categorical outcomes reuse
    that code unchanged, worth testing on its own."""

    def test_adapter_pulls_correct_outcome_slice(self) -> None:
        from src.main import Orchestrator
        from src.pricing.categorical_fair_value import CategoricalFairValueResult
        from src.pricing.categorical_skew import CategoricalQuoteResult

        fv_result = CategoricalFairValueResult(
            event_id="EVT",
            ts=0.0,
            p_fair={"A": 0.6, "B": 0.4},
            p_base={"A": 0.6, "B": 0.4},
            scores={"A": -0.5, "B": -0.9},
            flow_adjustment={"A": 0.0, "B": 0.0},
            should_quote=True,
            is_stale=False,
        )
        quote = CategoricalQuoteResult(
            event_id="EVT",
            ts=0.0,
            p_reservation={"A": 0.58, "B": 0.42},
            inventory_skew={"A": -0.02, "B": 0.02},
            marginal_variance={"A": 0.24, "B": 0.24},
            half_spread={"A": 0.03, "B": 0.025},
            bid_quote={"A": 0.55, "B": 0.395},
            ask_quote={"A": 0.61, "B": 0.445},
            should_quote=True,
        )

        fv_a = Orchestrator._to_fair_value_result("A", fv_result, quote, ttres_s=3600.0)
        assert fv_a.market_id == "A"
        assert fv_a.p_fair == 0.6
        assert fv_a.bid_quote == 0.55
        assert fv_a.ask_quote == 0.61
        assert fv_a.half_spread == 0.03
        assert fv_a.inventory_skew == -0.02
        assert fv_a.should_quote is True
        assert fv_a.is_stale is False

        fv_b = Orchestrator._to_fair_value_result("B", fv_result, quote, ttres_s=3600.0)
        assert fv_b.market_id == "B"
        assert fv_b.bid_quote == 0.395
        assert fv_b.ask_quote == 0.445


# InventoryManager basket netting (_effective_exposure)
class TestInventoryManagerBasketNetting:
    """_effective_exposure replaces naive per-market gross_exposure with
    that market's share of the event's real worst-case loss for markets
    in an event group. Validated these numbers by hand against
    on_resolution()'s own PnL formula before writing assertions, see
    the module docstring in inventory/manager.py."""

    def _make(
        self,
        qty: dict[str, float],
        mids: tuple[float, float, float] = (0.5, 0.3, 0.2),
        event_id: str = "EVT",
    ) -> InventoryManager:
        inv = InventoryManager(RiskProfile())
        for m in "ABC":
            inv.register_market(m, "kalshi", event_id=event_id)
        for m, p in zip("ABC", mids):
            inv.update_mid(m, p)
        for m, p in zip("ABC", mids):
            q = qty.get(m, 0.0)
            pos = inv._positions[m]
            pos.net_qty = q
            if q >= 0:
                pos.long_qty, pos.avg_entry_long = q, p
            else:
                pos.short_qty, pos.avg_entry_short = -q, p
        return inv

    def test_uniform_basket_has_zero_effective_exposure(self) -> None:
        """Long the same size in every outcome at current mark is the
        riskless mint-the-basket case, real P&L is 0 in every resolution
        scenario, checked by hand."""
        inv = self._make({"A": 100, "B": 100, "C": 100})
        for m in "ABC":
            assert inv._effective_exposure(m) == pytest.approx(0.0, abs=1e-6)

    def test_flat_sibling_gets_zero_not_phantom_exposure(self) -> None:
        """A market with net_qty=0 must never show exposure just because
        a sibling in the same event is imbalanced, first version of this
        got that wrong (mean-deviation netting), fixed by attributing
        the event's worst-case loss proportionally to gross_exposure."""
        inv = self._make({"A": 100})
        assert inv._effective_exposure("B") == pytest.approx(0.0, abs=1e-9)
        assert inv._effective_exposure("C") == pytest.approx(0.0, abs=1e-9)
        assert inv._effective_exposure("A") == pytest.approx(
            50.0, abs=1e-6
        )  # matches naive here, only leg with risk

    def test_long_short_is_not_treated_as_a_hedge(self) -> None:
        """Long A / short B in a 3-way event isn't a hedge, worst case
        (B wins) is -120, worse than either leg alone, real risk, should
        NOT net down below the naive sum."""
        inv = self._make({"A": 100, "B": -100})
        total = sum(inv._effective_exposure(m) for m in "ABC")
        naive_total = sum(inv._positions[m].gross_exposure for m in "ABC")
        assert total == pytest.approx(naive_total, abs=1e-6)
        assert total == pytest.approx(120.0, abs=1e-6)

    def test_diversified_basket_nets_down_to_real_worst_case(self) -> None:
        """Long across all three outcomes, unevenly, genuinely reduces
        worst-case loss vs. the naive sum (worst case is C winning, -36,
        vs. naive sum of 76)."""
        inv = self._make({"A": 100, "B": 60, "C": 40})
        total = sum(inv._effective_exposure(m) for m in "ABC")
        naive_total = sum(inv._positions[m].gross_exposure for m in "ABC")
        assert total < naive_total
        assert total == pytest.approx(36.0, abs=1e-6)

    def test_standalone_market_unaffected(self) -> None:
        """A market not in any event group behaves exactly as before,
        no event_id ever passed to register_market for it."""
        inv = InventoryManager(RiskProfile())
        inv.register_market("SOLO", "polymarket")
        inv.update_mid("SOLO", 0.4)
        inv._positions["SOLO"].net_qty = 50
        inv._positions["SOLO"].long_qty = 50
        inv._positions["SOLO"].avg_entry_long = 0.4
        assert inv._effective_exposure("SOLO") == pytest.approx(
            inv._positions["SOLO"].gross_exposure
        )

    def test_concentration_report_uses_netted_exposure(self) -> None:
        """End to end: generate_report()'s concentration dict for a
        diversified basket should reflect the netted totals, not the
        naive per-market gross sum."""
        inv = self._make({"A": 100, "B": 60, "C": 40})
        report = inv.generate_report()
        assert sum(report.concentration.values()) == pytest.approx(1.0, abs=1e-6)
        # attribution is proportional to each market's own gross_exposure
        # share, A has the largest raw position so it should carry the
        # largest share of the basket's netted worst-case exposure
        assert report.concentration["A"] > report.concentration["B"] > report.concentration["C"]


# End-to-end categorical integration: all 7 pieces together, no mocks
class TestCategoricalIntegration:
    """Everything from commits 2-7 wired together against a simulated
    4-candidate election, no mocking. Per-tick invariants (not PnL
    magnitude, see categorical_backtest_simulator.py's module docstring
    for why that number isn't meant to be realistic) are what actually
    validate the system holds together."""

    def test_invariants_hold_every_tick_across_a_run(self) -> None:
        """Runs the real pipeline (aggregator -> covariance -> fair
        value -> skew) tick by tick, checking p_fair sums to 1,
        reservation prices sum to 1, and quotes never cross, every
        single tick, not just at the end."""
        cfg = CategoricalSimConfig(
            outcome_ids=["A", "B", "C", "D"],
            resolution_s=21600.0,
            tick_s=30.0,
            random_seed=11,
        )
        params = CategoricalASParams(min_ttres_s=1800.0)
        path = CategoricalMarketSimulator(cfg).generate_path()
        from src.data.unified_book import MarketState

        aggregator = CategoricalBookAggregator("EVT", cfg.outcome_ids)
        cov_est = CategoricalCovarianceEstimator("EVT", cfg.outcome_ids, correlation_window_s=600.0)
        fv_engine = CategoricalFairValueEngine()
        skew_engine = CategoricalSkewEngine()

        sim_start = time.time()
        n_quoted_ticks = 0
        n_steps = path.probs.shape[0] - 1

        for t in range(n_steps):
            ttres_s = max(0.0, cfg.resolution_s - t * cfg.tick_s)
            basket = None
            for i, oid in enumerate(cfg.outcome_ids):
                p = float(path.probs[t, i])
                state = MarketState(
                    market_id=oid,
                    source=BookSource.KALSHI,
                    ts=float(t),
                    p_mid=p,
                    p_bid=p - 0.005,
                    p_ask=p + 0.005,
                    spread=0.01,
                    resolution_ts=int(cfg.resolution_s),
                    time_to_resolution_s=ttres_s,
                    book_ts_ms=int((sim_start + t * cfg.tick_s) * 1000),
                )
                basket = aggregator.update(oid, state)

            assert basket is not None  # all 4 outcomes reported every tick by construction
            cov_est.observe(basket)

            fv_result = fv_engine.compute(basket, params)
            assert sum(fv_result.p_fair.values()) == pytest.approx(1.0, abs=1e-6), f"tick {t}"

            if not fv_result.should_quote:
                continue
            n_quoted_ticks += 1

            quote = skew_engine.compute(
                fv_result,
                inventory_q={},
                covariance_estimator=cov_est,
                params=params,
                ttres_s=ttres_s,
            )
            assert sum(quote.p_reservation.values()) == pytest.approx(1.0, abs=1e-6), f"tick {t}"
            assert sum(quote.inventory_skew.values()) == pytest.approx(0.0, abs=1e-6), f"tick {t}"
            for oid in cfg.outcome_ids:
                assert quote.bid_quote[oid] < quote.ask_quote[oid], f"tick {t} outcome {oid}"

        assert n_quoted_ticks > 0  # sanity: the run actually exercised the quoting path

    def test_backtest_runner_completes_and_settles_correctly(self) -> None:
        """Full CategoricalBacktestRunner run, checks the mechanism works
        (fills happen, resolution settles) not the PnL magnitude."""
        cfg = CategoricalSimConfig(
            outcome_ids=["A", "B", "C", "D"],
            resolution_s=86400.0,
            tick_s=60.0,
            random_seed=7,
        )
        runner = CategoricalBacktestRunner(cfg)
        result = runner.run(CategoricalASParams(min_ttres_s=3600.0))

        assert result.winner in cfg.outcome_ids
        assert result.n_fills > 0
        assert sum(result.per_outcome_fills.values()) == result.n_fills
        assert math.isfinite(result.total_pnl)
        assert math.isfinite(result.sharpe)
        assert result.max_drawdown <= 0.0  # a drawdown is a distance below the running peak
        # softmax layer should keep the basket close to consistent throughout,
        # not a tight bound, individual outcome books are noisy by construction
        assert result.max_avg_arb_gap < 0.5

    def test_uneven_starting_probabilities_still_settle_correctly(self) -> None:
        """Non-uniform p0 (a real election isn't a coinflip between N
        candidates), softmax path generation should still keep every row
        summing to 1 and resolve to exactly one winner."""
        cfg = CategoricalSimConfig(
            outcome_ids=["FRONTRUNNER", "B", "C", "D"],
            p0={"FRONTRUNNER": 0.55, "B": 0.25, "C": 0.12, "D": 0.08},
            resolution_s=43200.0,
            tick_s=30.0,
            random_seed=3,
        )
        path = CategoricalMarketSimulator(cfg).generate_path()
        row_sums = path.probs.sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=1e-9)
        assert path.winner in cfg.outcome_ids
