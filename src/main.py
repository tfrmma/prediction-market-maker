"""
Orchestrator. Wires the feeds, book registry, pricing engine, order
manager, hedge engine and risk engine together and runs the strategy loop.

RiskEngine runs independently and owns kill_event; everything else checks
it before acting.
"""

from __future__ import annotations

import asyncio
import math
import signal
import time

import aiohttp
import structlog

try:
    import uvloop  # Linux/macOS only, no Windows support upstream
except ImportError:
    uvloop = None

from config.settings import Settings, Venue, get_settings
from src.data.base_feed import FeedHealth, FeedStatus
from src.data.categorical_book import CategoricalBookAggregator
from src.data.kalshi_feed import KalshiFeed, KalshiOwnFill
from src.data.polymarket_feed import (
    PolyMarket,
    PolymarketFeed,
    PolymarketUserFeed,
    PolyOwnFill,
)
from src.data.polymarket_market_resolver import PolymarketMarketResolver, ResolvedMarket
from src.data.unified_book import BookRegistry, BookSource, MarketState
from src.execution.eip712_signer import EIP712Signer
from src.execution.kalshi_auth import KalshiRsaSigner
from src.execution.kalshi_order_manager import KalshiOrderManager
from src.execution.order_manager import OrderManager
from src.execution.order_types import FlickeringFilter
from src.execution.polymarket_auth import PolyL2Auth, PolyL2Credentials
from src.execution.reconciliation import StartupReconciler
from src.hedging.delta_hedge import HedgeEngine
from src.hedging.hyperliquid_price_feed import HyperliquidPriceFeed
from src.hedging.hyperliquid_signer import HyperliquidSigner
from src.inventory.manager import InventoryManager
from src.pricing.categorical_fair_value import (
    CategoricalASParams,
    CategoricalFairValueEngine,
    CategoricalParameterCalibrator,
)
from src.pricing.categorical_skew import CategoricalSkewEngine
from src.pricing.covariance import CategoricalCovarianceEstimator
from src.pricing.fair_value import (
    ASBinaryParams,
    FairValueEngine,
    FairValueResult,
    ParameterCalibrator,
)
from src.pricing.sizing import compute_order_size_usd
from src.risk.engine import RiskEngine

logger = structlog.get_logger(__name__)


class Orchestrator:
    """Owns the lifecycle of the whole market making stack."""

    STRATEGY_LOOP_INTERVAL_S: float = 0.1  # 100ms quoting cycle
    CALIBRATION_INTERVAL_S: float = 300.0  # re-calibrate params every 5 min
    FEED_DOWN_KILL_THRESHOLD_S: float = 15.0  # a feed dark this long trips the kill switch

    def __init__(self, settings: Settings):
        self._cfg = settings
        self._kill_event = asyncio.Event()
        self._state_queue: asyncio.Queue[MarketState] = asyncio.Queue(maxsize=1000)
        self._feed_queue: asyncio.Queue = asyncio.Queue(maxsize=5000)
        self._fill_queue: asyncio.Queue = asyncio.Queue(maxsize=1000)
        self._health_queue: asyncio.Queue = asyncio.Queue(maxsize=500)

        # Per-market state
        self._last_mid: dict[str, float] = {}
        self._params: dict[str, ASBinaryParams] = {}
        self._calibrators: dict[str, ParameterCalibrator] = {}

        # Categorical (N-outcome) events, keyed by event_id. market_to_event
        # is the reverse lookup the strategy loop uses to route a single
        # outcome's update through the basket pipeline instead of the
        # per-market binary one, see _handle_categorical_update.
        self._market_to_event: dict[str, str] = {}
        self._categorical_aggregators: dict[str, CategoricalBookAggregator] = {}
        self._categorical_cov: dict[str, CategoricalCovarianceEstimator] = {}
        self._categorical_params: dict[str, CategoricalASParams] = {}
        self._categorical_calibrators: dict[str, CategoricalParameterCalibrator] = {}
        self._categorical_last_p: dict[str, float] = {}  # per outcome market_id

        # Core components (initialized in setup())
        self._book_registry: BookRegistry = None
        self._pricing_engine = FairValueEngine()
        self._categorical_fv_engine = CategoricalFairValueEngine()
        self._categorical_skew_engine = CategoricalSkewEngine()
        self._risk_engine: RiskEngine = None
        self._order_manager: OrderManager = None
        self._kalshi_order_manager: KalshiOrderManager = None
        self._hedge_engine: HedgeEngine = None
        self._hl_price_feed: HyperliquidPriceFeed = None
        self._signer: EIP712Signer = None
        # single source of truth for position/collateral
        self._inventory_mgr: InventoryManager = None
        # condition_id -> ResolvedMarket (real token ids, neg_risk, tick size)
        self._resolved_poly: dict[str, ResolvedMarket] = {}
        # condition_id / kalshi ticker -> our market_id key. Fill events
        # come back keyed by the venue's own identifier, not ours.
        self._condition_to_mid: dict[str, str] = {}
        # last FeedHealth seen per feed name, health_queue used to just
        # get filled and never drained
        self._feed_health: dict[str, FeedHealth] = {}

    async def run(self) -> None:
        """Start all subsystems and run until kill signal."""
        await self._setup()

        tasks = [
            asyncio.create_task(self._run_feeds(), name="feeds"),
            asyncio.create_task(self._strategy_loop(), name="strategy"),
            asyncio.create_task(self._risk_engine.run(), name="risk"),
            asyncio.create_task(self._calibration_loop(), name="calibrator"),
            asyncio.create_task(self._monitor_kill(), name="kill_monitor"),
            asyncio.create_task(self._health_monitor(), name="health_monitor"),
        ]
        if self._hl_price_feed is not None:
            tasks.append(asyncio.create_task(self._hl_price_feed.run(), name="hl_price_feed"))

        logger.info("orchestrator_started", n_markets=len(self._cfg.markets))

        try:
            await asyncio.gather(*tasks)
        except asyncio.CancelledError:
            logger.info("orchestrator_shutdown")
        finally:
            await self._shutdown_all(tasks)

    # Setup
    async def _setup(self) -> None:
        poly_creds = self._cfg.polymarket
        hl_creds = self._cfg.hyperliquid

        # EIP-712 signer
        if poly_creds:
            self._signer = EIP712Signer(poly_creds.private_key)

        # Shared HTTP session
        self._http_session = aiohttp.ClientSession(
            connector=aiohttp.TCPConnector(limit=50, ssl=True),
        )

        # without this OrderManager's requests go out unauthenticated and 401
        l2_auth = None
        if poly_creds and self._signer is not None:
            l2_auth = PolyL2Auth(
                PolyL2Credentials(
                    api_key=poly_creds.api_key,
                    secret=poly_creds.api_secret,
                    passphrase=poly_creds.api_passphrase,
                    address=self._signer.address,
                )
            )

        # resolve real yes/no token ids + neg_risk off the CLOB, the old
        # condition_id + "_YES" placeholder never matched anything real
        poly_market_ids = [
            mid for mid, mconf in self._cfg.markets.items() if mconf.venue == Venue.POLYMARKET
        ]
        kalshi_market_ids = [
            mid for mid, mconf in self._cfg.markets.items() if mconf.venue == Venue.KALSHI
        ]
        if poly_market_ids and poly_creds:
            resolver = PolymarketMarketResolver(self._cfg.poly_rest_url, self._http_session)
            for mid in poly_market_ids:
                resolved = await resolver.resolve(self._cfg.markets[mid].condition_id)
                if resolved is None:
                    logger.error("poly_market_unresolved", market_id=mid)
                    continue
                self._resolved_poly[mid] = resolved

        # Order manager
        self._order_manager = OrderManager(
            http_session=self._http_session,
            signer=self._signer,
            risk_profile=next(iter(self._cfg.markets.values())).risk,
            rest_url=self._cfg.poly_rest_url,
            flickering_filter=FlickeringFilter(),
            l2_auth=l2_auth,
        )

        if self._cfg.kalshi:
            kalshi_rsa = KalshiRsaSigner(self._cfg.kalshi.private_key_pem)
            self._kalshi_order_manager = KalshiOrderManager(
                http_session=self._http_session,
                api_key_id=self._cfg.kalshi.api_key_id,
                rsa_signer=kalshi_rsa,
                risk_profile=next(iter(self._cfg.markets.values())).risk,
                rest_url=self._cfg.kalshi_rest_url,
            )

        reconciler = StartupReconciler(self._http_session)

        # inventory manager: position size, VWAP cost basis, realized PnL
        self._inventory_mgr = InventoryManager(
            risk_profile=next(iter(self._cfg.markets.values())).risk,
        )
        if poly_creds and l2_auth is not None:
            poly_balance = await reconciler.fetch_poly_balance(self._cfg.poly_rest_url, l2_auth)
            self._inventory_mgr.register_account("polymarket", "pUSD", balance=poly_balance)
        if self._cfg.kalshi:
            kalshi_balance = await reconciler.fetch_kalshi_balance(
                self._cfg.kalshi_rest_url,
                self._cfg.kalshi.api_key_id,
                kalshi_rsa,
            )
            self._inventory_mgr.register_account("kalshi", "USD", balance=kalshi_balance)

        # Book registry
        self._book_registry = BookRegistry(self._state_queue)
        for mid, mconf in self._cfg.markets.items():
            source = BookSource.POLYMARKET if mconf.venue == Venue.POLYMARKET else BookSource.KALSHI
            self._book_registry.register(mid, source, mconf.resolution_ts)
            self._inventory_mgr.register_market(mid, mconf.venue.value)
            self._condition_to_mid[mconf.condition_id] = mid
            self._last_mid[mid] = 0.0
            self._params[mid] = ASBinaryParams()
            self._calibrators[mid] = ParameterCalibrator(ASBinaryParams())

        # Categorical event groups: build one aggregator + covariance
        # estimator per event, and point every member outcome at its
        # event_id so the strategy loop knows to route it differently.
        for event_id, group in self._cfg.event_groups.items():
            self._categorical_aggregators[event_id] = CategoricalBookAggregator(
                event_id,
                group.outcome_ids,
            )
            self._categorical_cov[event_id] = CategoricalCovarianceEstimator(
                event_id,
                group.outcome_ids,
                correlation_window_s=group.correlation_window_s,
            )
            self._categorical_params[event_id] = CategoricalASParams()
            self._categorical_calibrators[event_id] = CategoricalParameterCalibrator(
                event_id,
                self._categorical_params[event_id],
            )
            for mid in group.outcome_ids:
                self._market_to_event[mid] = event_id
                self._inventory_mgr.register_market(mid, group.venue.value, event_id=event_id)

        # Risk engine
        self._risk_engine = RiskEngine(
            risk_profile=next(iter(self._cfg.markets.values())).risk,
            kill_event=self._kill_event,
        )

        # Startup reconciliation: pull real positions and flatten any
        # resting orders left over from a previous run. Skipping this
        # means InventoryManager starts at zero while the exchange might
        # be holding a real position, and any pre-existing order sits
        # there un-tracked until it fills or someone cancels it by hand.
        if poly_market_ids and poly_creds:
            poly_positions = await reconciler.reconcile_polymarket(
                wallet_address=self._signer.address,
                data_api_url=self._cfg.poly_data_api_url,
                clob_rest_url=self._cfg.poly_rest_url,
                l2_auth=l2_auth,
                condition_to_mid=self._condition_to_mid,
            )
            for pos in poly_positions:
                self._inventory_mgr.seed_position(pos.market_id, pos.net_qty, pos.avg_entry)

        if kalshi_market_ids and self._cfg.kalshi:
            kalshi_positions = await reconciler.reconcile_kalshi(
                rest_url=self._cfg.kalshi_rest_url,
                api_key_id=self._cfg.kalshi.api_key_id,
                rsa_signer=kalshi_rsa,
                ticker_to_mid=self._condition_to_mid,
            )
            for pos in kalshi_positions:
                self._inventory_mgr.seed_position(pos.market_id, pos.net_qty, pos.avg_entry)

        # Hedge engine
        if hl_creds:
            coins = sorted(
                {
                    mconf.underlying_symbol
                    for mconf in self._cfg.markets.values()
                    if mconf.underlying_symbol
                }
            )
            self._hl_price_feed = HyperliquidPriceFeed(self._cfg.hl_rest_url, coins)
            hl_signer = HyperliquidSigner(
                hl_creds.private_key,
                is_mainnet=next(iter(self._cfg.markets.values())).hedge.is_mainnet,
            )
            self._hedge_engine = HedgeEngine(
                profile=next(iter(self._cfg.markets.values())).hedge,
                hl_url=self._cfg.hl_rest_url,
                signer=hl_signer,
                asset_index_fn=self._hl_price_feed.get_asset_index,
                sz_decimals_fn=self._hl_price_feed.get_sz_decimals,
            )
            for mid in self._cfg.markets:
                self._hedge_engine.register_market(mid)

    # Feed runner
    async def _run_feeds(self) -> None:
        """Launch WebSocket feeds and route events to BookRegistry."""
        tasks = []

        # Polymarket feed
        poly_markets_cfg = [m for m in self._cfg.markets.values() if m.venue == Venue.POLYMARKET]
        if poly_markets_cfg and self._cfg.polymarket:
            poly_markets = [
                PolyMarket(
                    condition_id=m.condition_id,
                    yes_token_id=self._resolved_poly[mid].yes_token_id,
                    no_token_id=self._resolved_poly[mid].no_token_id,
                    neg_risk=self._resolved_poly[mid].neg_risk,
                )
                for mid, m in self._cfg.markets.items()
                if m.venue == Venue.POLYMARKET and mid in self._resolved_poly
            ]
            if len(poly_markets) < len(poly_markets_cfg):
                logger.warning(
                    "some_poly_markets_unresolved",
                    resolved=len(poly_markets),
                    configured=len(poly_markets_cfg),
                )
            feed = PolymarketFeed(
                ws_url=self._cfg.poly_ws_url,
                markets=poly_markets,
                out_queue=self._feed_queue,
                health_queue=self._health_queue,
            )
            tasks.append(asyncio.create_task(feed.run(), name="poly_feed"))

            # user channel: our own fills. without this the bot never learns
            # about its own fills and inventory just sits at zero forever
            user_feed = PolymarketUserFeed(
                ws_url=self._cfg.poly_ws_url.replace("/ws/market", "/ws/user"),
                condition_ids=[m.condition_id for m in poly_markets_cfg],
                api_key=self._cfg.polymarket.api_key,
                api_secret=self._cfg.polymarket.api_secret,
                api_passphrase=self._cfg.polymarket.api_passphrase,
                out_queue=self._fill_queue,
                health_queue=self._health_queue,
            )
            tasks.append(asyncio.create_task(user_feed.run(), name="poly_user_feed"))
            tasks.append(asyncio.create_task(self._fill_dispatch(), name="fill_dispatch"))

        # Kalshi feed
        kalshi_cfg = [m for m in self._cfg.markets.values() if m.venue == Venue.KALSHI]
        if kalshi_cfg and self._cfg.kalshi:
            feed = KalshiFeed(
                ws_url=self._cfg.kalshi_ws_url,
                tickers=[m.condition_id for m in kalshi_cfg],
                api_key_id=self._cfg.kalshi.api_key_id,
                private_key_pem=self._cfg.kalshi.private_key_pem,
                out_queue=self._feed_queue,
                health_queue=self._health_queue,
            )
            tasks.append(asyncio.create_task(feed.run(), name="kalshi_feed"))

        # Dispatch loop: feed_queue -> BookRegistry (or fill dispatch for
        # Kalshi's own-fill events, which arrive on the same connection
        # as book data since Kalshi auths the whole socket up front)
        async def dispatch():
            while not self._kill_event.is_set():
                try:
                    event = await asyncio.wait_for(self._feed_queue.get(), timeout=1.0)
                    if isinstance(event, KalshiOwnFill):
                        await self._handle_kalshi_fill(event)
                        continue
                    await self._book_registry.process(event)
                    self._risk_engine.on_book_update("", time.monotonic())
                except TimeoutError:
                    continue

        tasks.append(asyncio.create_task(dispatch(), name="dispatch"))
        await asyncio.gather(*tasks)

    def _correlated_exposure_usd(self, market_id: str, underlying_symbol: str | None) -> float:
        """
        Sum of abs(net_delta_usd) across every OTHER market that shares
        this one's underlying_symbol. Two markets on the same underlying
        aren't independent risk (a BTC-100k market and a BTC-105k market
        move together), sizing them as if they were understates the real
        combined exposure. None/"" means no underlying configured, which
        we treat as uncorrelated with everything, since we have no basis
        to say otherwise.
        """
        if not underlying_symbol:
            return 0.0

        total = 0.0
        for other_mid, other_mconf in self._cfg.markets.items():
            if other_mid == market_id or other_mconf.underlying_symbol != underlying_symbol:
                continue
            pos = self._inventory_mgr.get_position(other_mid)
            if pos is not None:
                total += abs(pos.net_delta_usd)
        return total

    # Fill dispatch
    def _apply_fill(
        self, market_id: str, order_id: str, side: str, price: float, size: float
    ) -> None:
        """Shared by both venues: push the fill through OrderManager,
        InventoryManager (source of truth), and RiskEngine."""
        mconf = self._cfg.markets.get(market_id)
        if mconf is None:
            return

        mgr = self._order_manager if mconf.venue == Venue.POLYMARKET else self._kalshi_order_manager
        mgr.mark_filled(order_id, size)

        collateral_used = price * size if side == "BUY" else (1 - price) * size
        realized = self._inventory_mgr.on_fill(
            market_id=market_id,
            fill_side=side,
            fill_price=price,
            fill_qty=size,
            collateral_used=collateral_used,
        )

        mid_at_fill = self._last_mid.get(market_id, price)
        self._risk_engine.on_fill(
            market_id=market_id,
            order_id=order_id,
            fill_price=price,
            fill_size=size,
            side=side,
            mid_at_fill=mid_at_fill,
            realized_pnl=realized,
        )

        logger.info(
            "fill_dispatched",
            market_id=market_id,
            venue=mconf.venue.value,
            side=side,
            price=round(price, 4),
            size=size,
            realized_pnl=round(realized, 4),
            net_qty=round(self._inventory_mgr.get_net_qty(market_id), 2),
        )

    async def _handle_kalshi_fill(self, ev: KalshiOwnFill) -> None:
        market_id = self._condition_to_mid.get(ev.market_ticker)
        if market_id is None:
            return
        # action "buy"/"sell" on the yes leg maps straight onto our BUY/SELL
        side = "BUY" if ev.action == "buy" else "SELL"
        self._apply_fill(market_id, ev.order_id, side, ev.yes_price, ev.count)

    async def _fill_dispatch(self) -> None:
        """Polymarket own-fill events, drained off _fill_queue since the
        user channel is a separate websocket connection there."""
        while not self._kill_event.is_set():
            try:
                ev = await asyncio.wait_for(self._fill_queue.get(), timeout=1.0)
            except TimeoutError:
                continue

            if not isinstance(ev, PolyOwnFill):
                continue
            market_id = self._condition_to_mid.get(ev.condition_id)
            if market_id is None:
                continue

            self._apply_fill(market_id, ev.order_id, ev.side, ev.price, ev.size)

    # Strategy loop
    async def _strategy_loop(self) -> None:
        """Main quoting loop, drains state_queue and updates quotes per
        market. Markets belonging to an EventGroupConfig get routed
        through the categorical (softmax + multi-asset skew) pipeline
        instead, see _handle_categorical_update."""
        while not self._kill_event.is_set():
            try:
                state: MarketState = await asyncio.wait_for(self._state_queue.get(), timeout=1.0)
            except TimeoutError:
                continue

            if self._kill_event.is_set():
                break

            mid_id = state.market_id
            mconf = self._cfg.markets.get(mid_id)
            if mconf is None:
                continue

            # Update risk engine mark + inventory mark-to-market, same for
            # every market regardless of which pricing engine handles it
            self._risk_engine.on_market_update(mid_id, state.p_mid)
            self._inventory_mgr.update_mid(mid_id, state.p_mid)

            event_id = self._market_to_event.get(mid_id)
            if event_id is not None:
                await self._handle_categorical_update(event_id, mid_id, state)
                continue

            # Flow delta for calibration
            prev_mid = self._last_mid.get(mid_id, state.p_mid)
            delta_mid = state.p_mid - prev_mid
            self._last_mid[mid_id] = state.p_mid
            self._calibrators[mid_id].observe(
                cvd=state.cvd,
                ofi_norm=state.imbalance,
                delta_mid_next=delta_mid,
            )

            # Compute fair value
            params = self._params[mid_id]
            apply_bias = mconf.venue == Venue.KALSHI
            fv = self._pricing_engine.compute(
                state=state,
                inventory_q=self._inventory_mgr.get_net_qty(mid_id),
                params=params,
                apply_bias_correction=apply_bias,
            )

            # Log key pricing metrics
            logger.debug(
                "quote_computed",
                market_id=mid_id,
                p_fair=round(fv.p_fair, 4),
                bid=round(fv.bid_quote, 4),
                ask=round(fv.ask_quote, 4),
                spread_bps=round(fv.half_spread * 2 * 10_000, 1),
                inv_skew=round(fv.inventory_skew, 5),
                cvd=round(state.cvd, 4),
                ofi=round(state.ofi, 5),
            )

            await self._place_quotes_and_hedge(mid_id, mconf, state, fv)

    async def _handle_categorical_update(
        self, event_id: str, mid_id: str, state: MarketState
    ) -> None:
        """One outcome's update, buffered until every outcome in the event
        has reported at least once, then the whole basket is priced and
        quoted together so the N outcomes stay consistent."""
        basket = self._categorical_aggregators[event_id].update(mid_id, state)
        if basket is None:
            return  # still waiting on the rest of this event's outcomes

        cov_est = self._categorical_cov[event_id]
        cov_est.observe(basket)

        # Flow calibration: pool (cvd, ofi) -> delta_ln(p) observations
        # across every outcome into this event's shared calibrator, same
        # pattern as the binary path's self._calibrators[mid_id].observe(...)
        calibrator = self._categorical_calibrators[event_id]
        for oid, outcome_state in basket.outcomes.items():
            prev_p = self._categorical_last_p.get(oid, outcome_state.p_mid)
            delta_ln_p = math.log(max(outcome_state.p_mid, 1e-6)) - math.log(max(prev_p, 1e-6))
            self._categorical_last_p[oid] = outcome_state.p_mid
            calibrator.observe_flow(
                cvd=outcome_state.cvd,
                ofi_norm=outcome_state.imbalance,
                delta_ln_p_next=delta_ln_p,
            )

        params = self._categorical_params[event_id]
        fv_result = self._categorical_fv_engine.compute(basket, params)

        ttres_s = min(s.time_to_resolution_s for s in basket.outcomes.values())
        quote_result = self._categorical_skew_engine.compute(
            fv_result,
            inventory_q={oid: self._inventory_mgr.get_net_qty(oid) for oid in basket.outcomes},
            covariance_estimator=cov_est,
            params=params,
            ttres_s=ttres_s,
        )

        logger.debug(
            "categorical_quote_computed",
            event_id=event_id,
            p_fair={oid: round(p, 4) for oid, p in fv_result.p_fair.items()},
            should_quote=quote_result.should_quote,
            sum_p_bid=round(basket.sum_p_bid, 4),
            sum_p_ask=round(basket.sum_p_ask, 4),
        )

        if self._kill_event.is_set():
            return

        for oid, outcome_state in basket.outcomes.items():
            outcome_mconf = self._cfg.markets.get(oid)
            if outcome_mconf is None:
                continue
            fv = self._to_fair_value_result(oid, fv_result, quote_result, ttres_s)
            await self._place_quotes_and_hedge(oid, outcome_mconf, outcome_state, fv)

    @staticmethod
    def _to_fair_value_result(outcome_id, fv_result, quote_result, ttres_s) -> FairValueResult:
        """Adapts one outcome's slice of the categorical output into the
        shape update_quotes() already knows how to consume, so
        order_manager.py / kalshi_order_manager.py don't need to change
        at all, they only ever read should_quote/bid_quote/ask_quote/
        half_spread off this."""
        return FairValueResult(
            market_id=outcome_id,
            ts=time.monotonic(),
            p_fair=fv_result.p_fair[outcome_id],
            p_reservation=quote_result.p_reservation[outcome_id],
            bid_quote=quote_result.bid_quote[outcome_id],
            ask_quote=quote_result.ask_quote[outcome_id],
            half_spread=quote_result.half_spread[outcome_id],
            p_base=fv_result.p_base[outcome_id],
            flow_adjustment=fv_result.flow_adjustment[outcome_id],
            inventory_skew=quote_result.inventory_skew[outcome_id],
            binary_vol=quote_result.marginal_variance[outcome_id],
            ttres_years=ttres_s / FairValueEngine.SECONDS_PER_YEAR,
            should_quote=quote_result.should_quote,
            is_stale=fv_result.is_stale,
        )

    async def _place_quotes_and_hedge(
        self, mid_id: str, mconf, state: MarketState, fv: FairValueResult
    ) -> None:
        """Size, quote and (if configured) hedge one market. Shared by the
        binary and categorical paths, fv only ever needs to look like a
        FairValueResult, see _to_fair_value_result for the categorical side."""
        if not self._kill_event.is_set():
            order_size_usd = compute_order_size_usd(
                edge_bps=fv.half_spread * 10_000,
                sigma=state.realized_vol_1m,
                free_collateral_usd=self._inventory_mgr.get_free_collateral(mconf.venue.value),
                risk_profile=mconf.risk,
                correlated_exposure_usd=self._correlated_exposure_usd(
                    mid_id, mconf.underlying_symbol
                ),
            )
            if mconf.venue == Venue.POLYMARKET:
                resolved = self._resolved_poly.get(mid_id)
                if resolved is None:
                    return  # never resolved at startup, can't quote safely
                await self._order_manager.update_quotes(
                    state=state,
                    fv=fv,
                    yes_token_id=resolved.yes_token_id,
                    inventory_q=self._inventory_mgr.get_net_qty(mid_id),
                    order_size_usd=order_size_usd,
                    neg_risk=resolved.neg_risk,
                    tick_size=resolved.tick_size,
                )
            elif self._kalshi_order_manager:
                await self._kalshi_order_manager.update_quotes(
                    state=state,
                    fv=fv,
                    ticker=mconf.condition_id,
                    inventory_q=self._inventory_mgr.get_net_qty(mid_id),
                    order_size_usd=order_size_usd,
                )

        # Trigger hedge if needed
        if self._hedge_engine and mconf.hedge.enabled and mconf.underlying_symbol:
            coin = mconf.underlying_symbol
            S_perp = self._hl_price_feed.get_mid(coin) if self._hl_price_feed else None
            sigma_perp = self._hl_price_feed.get_realized_vol(coin) if self._hl_price_feed else None
            K_strike = mconf.underlying_strike

            if S_perp is None or sigma_perp is None or K_strike is None:
                # missing live price, not enough vol history yet, or no
                # strike configured for this market, skip rather than
                # hedge off a guess
                logger.debug(
                    "hedge_skipped_missing_data",
                    market_id=mid_id,
                    has_price=S_perp is not None,
                    has_vol=sigma_perp is not None,
                    has_strike=K_strike is not None,
                )
                return

            instr = await self._hedge_engine.compute_and_hedge(
                market_id=mid_id,
                inventory_q=self._inventory_mgr.get_net_qty(mid_id),
                p_mid=state.p_mid,
                S_perp=S_perp,
                K_strike=K_strike,
                sigma_perp=sigma_perp,
                T_res_s=state.time_to_resolution_s,
                perp_symbol=coin,
            )
            if instr:
                await self._hedge_engine.execute_hedge(
                    self._http_session, instr, S_perp, sigma_perp
                )

    # Calibration loop
    async def _calibration_loop(self) -> None:
        while not self._kill_event.is_set():
            await asyncio.sleep(self.CALIBRATION_INTERVAL_S)
            for mid_id, cal in self._calibrators.items():
                updated = cal.recalibrate()
                self._params[mid_id] = updated
                logger.info(
                    "params_updated",
                    market_id=mid_id,
                    alpha=round(updated.alpha, 6),
                    beta=round(updated.beta, 6),
                    gamma=round(updated.gamma, 5),
                )
            for event_id, cat_cal in self._categorical_calibrators.items():
                updated = cat_cal.recalibrate_flow()
                self._categorical_params[event_id] = updated
                logger.info(
                    "categorical_params_updated",
                    event_id=event_id,
                    alpha=round(updated.alpha, 6),
                    beta=round(updated.beta, 6),
                )
            for event_id, cov_est in self._categorical_cov.items():
                group = self._cfg.event_groups[event_id]
                current_p_mid = {
                    oid: self._categorical_last_p[oid]
                    for oid in group.outcome_ids
                    if oid in self._categorical_last_p
                }
                if len(current_p_mid) == len(group.outcome_ids):
                    cov_est.maybe_reset_reference(current_p_mid)

    # Kill monitor
    async def _monitor_kill(self) -> None:
        await self._kill_event.wait()
        logger.critical(
            "KILL_SWITCH_ACTIVE",
            reason=self._risk_engine.status.kill_reason,
        )
        # Cancel all orders immediately
        for mid in self._cfg.markets:
            try:
                await self._order_manager._cancel_all(mid, reason="kill_switch")
            except Exception as exc:  # noqa: BLE001 -- must never let one
                # market's cancel failure stop the rest from being attempted
                # Kill-switch cancel failing silently is exactly the kind of
                # thing that must be loud: the operator needs to know a
                # resting order may still be live after an emergency stop.
                logger.error("kill_switch_cancel_failed", market_id=mid, error=str(exc))

    async def _health_monitor(self) -> None:
        """
        Feeds push a FeedHealth snapshot into health_queue on every
        connect/disconnect/reconnect. We track the latest per feed, log
        on any status change, and, if a feed stays down past
        FEED_DOWN_KILL_THRESHOLD_S, trip the kill switch ourselves.

        `_check_stale_book` on RiskEngine only watches one global
        timestamp that any venue's traffic refreshes, so Kalshi going
        dark while Polymarket keeps flowing would never trip it, we'd
        just keep quoting Kalshi off a book that stopped updating.
        Per-feed downtime tracking here is what actually catches that.
        """
        STALE_LAG_MS = 2_000.0
        down_since: dict[str, float] = {}
        killed_for: set = set()

        while not self._kill_event.is_set():
            try:
                health: FeedHealth = await asyncio.wait_for(self._health_queue.get(), timeout=1.0)
                prev = self._feed_health.get(health.venue)
                self._feed_health[health.venue] = health

                status_changed = prev is None or prev.status != health.status
                if status_changed and health.status != FeedStatus.CONNECTED:
                    logger.warning(
                        "feed_status_degraded",
                        venue=health.venue,
                        status=health.status.value,
                        reconnects=health.reconnect_count,
                        seq_gaps=health.sequence_gaps,
                    )
                elif status_changed and health.status == FeedStatus.CONNECTED:
                    logger.info("feed_status_recovered", venue=health.venue)
                    down_since.pop(health.venue, None)
                    killed_for.discard(health.venue)

                if health.status == FeedStatus.CONNECTED and health.feed_lag_ms > STALE_LAG_MS:
                    logger.warning(
                        "feed_lag_high",
                        venue=health.venue,
                        lag_ms=round(health.feed_lag_ms, 1),
                    )

                if health.status != FeedStatus.CONNECTED:
                    down_since.setdefault(health.venue, time.monotonic())

            except TimeoutError:
                pass  # still fall through to the downtime check below

            now = time.monotonic()
            for venue, since in down_since.items():
                downtime = now - since
                if downtime > self.FEED_DOWN_KILL_THRESHOLD_S and venue not in killed_for:
                    killed_for.add(venue)
                    self._risk_engine.trigger_feed_desync(
                        venue,
                        f"down for {downtime:.1f}s (threshold {self.FEED_DOWN_KILL_THRESHOLD_S:.0f}s)",
                    )

    def get_feed_health(self) -> dict[str, FeedHealth]:
        """Latest known health per feed, for whatever wants to surface it
        (a /health endpoint, a dashboard, alerting, take your pick)."""
        return dict(self._feed_health)

    # Shutdown
    async def _shutdown_all(self, tasks) -> None:
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self._http_session:
            await self._http_session.close()
        logger.info("orchestrator_clean_shutdown")


# Entrypoint
async def main() -> None:
    structlog.configure(
        processors=[
            structlog.stdlib.add_log_level,
            structlog.stdlib.add_logger_name,
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.JSONRenderer(),
        ]
    )

    settings = get_settings()
    orchestrator = Orchestrator(settings)

    loop = asyncio.get_event_loop()

    def handle_signal():
        logger.info("shutdown_signal_received")
        orchestrator._kill_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, handle_signal)

    await orchestrator.run()


if __name__ == "__main__":
    if uvloop is not None:
        uvloop.install()
    else:
        logger.warning(
            "uvloop_unavailable",
            detail="falling back to the default asyncio event loop",
        )
    asyncio.run(main())
