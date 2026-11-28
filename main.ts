// Momentum scalper for the pump.fun replay (agent-fun/replay/v2).
//
// Idea: most pump.fun coins die within minutes, but the ones that catch a bid
// early tend to run a long way before they roll over. So this bot only buys
// young coins that already show real buy pressure, risks a small fixed stake
// per coin, and exits with a hard take-profit, a hard stop-loss, a trailing
// stop once a trade is working, and a timeout for trades that go nowhere.
// It never sells short, never uses leverage, never reads the clock, the
// environment or Math.random: every decision comes from the replay state, so
// the two graded executions produce identical action logs.
//
// Guardrails it is built around: at most 5 open positions, at most 16 orders
// per batch, every round trip at least 0.01 SOL, and small stakes so a bad
// run of coins cannot draw the account down anywhere near 50%.
//
// Run by the grader as `node main.ts`; it speaks the replay protocol through
// the vendored shim (vendor/makefun-bot.ts), one reply per batch.

import {
  LAMPORTS_PER_SOL,
  runBot,
  type Batch,
  type BotState,
  type BuyInput,
  type SellInput,
} from './vendor/makefun-bot.ts';

// ---------------------------------------------------------------- tuning

/** SOL risked on each new coin (0.2 SOL). */
const STAKE_LAMPORTS = LAMPORTS_PER_SOL / 5n;
/** Smallest size cap worth buying into (0.02 SOL). */
const MIN_CAP_LAMPORTS = LAMPORTS_PER_SOL / 50n;
/** Slippage headroom: the replay fills 2 slots after the decision, and a
 *  rejected order costs nothing, but a fill that never happens costs the
 *  whole trade, so both sides are kept wide. */
const BUY_SLIPPAGE_BPS = 5000;
const SELL_SLIPPAGE_BPS = 5000;
/** Only coins this young (in slots) are candidates. */
const MAX_COIN_AGE_SLOTS = 300;
/** Minimum trades seen on a coin before it can be bought. */
const MIN_TRADES = 6;
/** Buy-side SOL must beat sell-side SOL by this factor. */
const MIN_BUY_DOMINANCE = 1.5;
/** Buy only if the price is up at least this much from creation... */
const MIN_RUN_UP = 1.05;
/** ...and not if it has already run this far (do not chase parabolas). */
const MAX_RUN_UP = 1.8;
/** Sell everything at +60% over the filled breakeven price. */
const TAKE_PROFIT_X = 1.6;
/** Sell everything at -35% under the filled breakeven price. */
const STOP_LOSS_X = 0.65;
/** Once a trade is up 25%, sell if it gives back 25% from its peak. */
const TRAIL_TRIGGER_X = 1.25;
const TRAIL_DROP_X = 0.75;
/** If a trade is still flat after this many slots, close it. */
const EXIT_AFTER_SLOTS = 900;
const STALE_EXIT_X = 1.1;

// ---------------------------------------------------------------- per-coin flow

interface CoinFlow {
  createdSlot: number;
  /** Quote-per-token price at creation (virtual reserves ratio). */
  firstPrice: number;
  trades: number;
  buySol: bigint;
  sellSol: bigint;
  /** True once the coin was bought, skipped, or its curve completed. */
  decided: boolean;
}

/** One open trade, tracked from the filled position the replay reports. */
interface Trade {
  entrySlot: number;
  /** SOL per token actually paid (cost incl. fees / tokens held). */
  breakeven: number;
  /** Best quote-per-token price seen since the fill. */
  peak: number;
}

const flows = new Map<string, CoinFlow>();
const trades = new Map<string, Trade>();
let buysSent = 0;
let sellsSent = 0;
let fillsSeen = 0;
let batchesSeen = 0;

/** Quote-per-token price from virtual reserves (0 when unusable). */
function priceOf(vQuote: bigint, vToken: bigint): number {
  if (vToken <= 0n || vQuote <= 0n) return 0;
  return Number(vQuote) / Number(vToken);
}

function foldEvents(state: BotState, batch: Batch): void {
  for (const e of batch.events) {
    if (e.event === 'CreateEvent') {
      if (!flows.has(e.mint)) {
        flows.set(e.mint, {
          createdSlot: e.slot,
          firstPrice: priceOf(BigInt(e.virtual_sol_reserves), BigInt(e.virtual_token_reserves)),
          trades: 0,
          buySol: 0n,
          sellSol: 0n,
          decided: false,
        });
      }
      continue;
    }
    if (e.event === 'TradeEvent') {
      let flow = flows.get(e.mint);
      if (flow === undefined) {
        // First sight through a trade (no CreateEvent delivered): seed it
        // from this trade's reserves so the coin is still tradable.
        flow = {
          createdSlot: e.slot,
          firstPrice: priceOf(BigInt(e.virtual_sol_reserves), BigInt(e.virtual_token_reserves)),
          trades: 0,
          buySol: 0n,
          sellSol: 0n,
          decided: false,
        };
        flows.set(e.mint, flow);
      }
      flow.trades += 1;
      if (e.is_buy) flow.buySol += BigInt(e.sol_amount);
      else flow.sellSol += BigInt(e.sol_amount);
      continue;
    }
    // CompleteEvent: the curve is done; never trade it again.
    const flow = flows.get(e.mint);
    if (flow !== undefined) flow.decided = true;
  }
}

/** Refresh the open-trade table from the positions the replay reports. */
function syncTrades(state: BotState): void {
  for (const [mint, holding] of state.positions) {
    const curve = state.curves.get(mint);
    const tokens = holding.token_amount;
    const breakeven = tokens > 0n ? Number(holding.cost_lamports) / Number(tokens) : 0;
    const now = curve !== undefined ? priceOf(curve.virtual_quote_reserves, curve.virtual_token_reserves) : 0;
    const prev = trades.get(mint);
    if (prev === undefined) {
      trades.set(mint, { entrySlot: state.slot, breakeven, peak: now });
    } else {
      prev.breakeven = breakeven;
      if (now > prev.peak) prev.peak = now;
    }
  }
  // Drop trades whose position is gone (sold, completed, or flattened).
  for (const mint of [...trades.keys()]) {
    if (!state.positions.has(mint)) trades.delete(mint);
  }
}

function hasPendingSell(state: BotState, mint: string): boolean {
  for (const p of state.pending.values()) {
    if (p.order.side === 'sell' && p.order.mint === mint) return true;
  }
  return false;
}

function hasPendingBuy(state: BotState, mint: string): boolean {
  for (const p of state.pending.values()) {
    if (p.order.side === 'buy' && p.order.mint === mint) return true;
  }
  return false;
}

/** Decide this batch's orders: exits first, then entries. */
function decideOrders(state: BotState, batch: Batch): Array<BuyInput | SellInput> {
  for (const f of batch.fills) if (f.status === 'filled') fillsSeen += 1;
  batchesSeen += 1;
  // Progress marker on stderr only (stdout carries replies alone). It fires
  // on a fixed batch count, never on the clock, so it stays deterministic.
  if (batchesSeen % 1000 === 0) {
    console.error(
      `batch ${batch.seq} slot=${state.slot} cash=${state.cash} ` +
        `open=${state.positions.size} buys=${buysSent} sells=${sellsSent} fills=${fillsSeen}`,
    );
  }
  foldEvents(state, batch);
  syncTrades(state);

  const { caps } = state.hello;
  const txFee = state.txFeeLamports();
  const orders: Array<BuyInput | SellInput> = [];

  // --- exits first: free slots and cash before opening anything new.
  for (const [mint, holding] of state.positions) {
    if (orders.length >= caps.max_orders_per_batch) break;
    if (hasPendingSell(state, mint)) continue;
    const trade = trades.get(mint);
    const curve = state.curves.get(mint);
    if (trade === undefined || curve === undefined || curve.complete) continue;
    if (holding.token_amount <= 0n) continue;
    const now = priceOf(curve.virtual_quote_reserves, curve.virtual_token_reserves);
    if (now <= 0 || trade.breakeven <= 0) continue;
    const up = now / trade.breakeven;
    const fromPeak = trade.peak > 0 ? now / trade.peak : 1;
    const age = state.slot - trade.entrySlot;
    const exit =
      up >= TAKE_PROFIT_X ||
      up <= STOP_LOSS_X ||
      (trade.peak >= trade.breakeven * TRAIL_TRIGGER_X && fromPeak <= TRAIL_DROP_X) ||
      (age >= EXIT_AFTER_SLOTS && up <= STALE_EXIT_X);
    if (!exit) continue;
    orders.push({
      side: 'sell',
      mint,
      token_amount: holding.token_amount,
      max_slippage_bps: SELL_SLIPPAGE_BPS,
    });
    sellsSent += 1;
  }

  // --- entries: young coins with early buy pressure and a real run-up.
  let free = state.freeCashLamports();
  let slots = caps.max_open_positions - state.committedPositionCount();
  for (const [mint, flow] of flows) {
    if (orders.length >= caps.max_orders_per_batch) break;
    if (slots <= 0) break;
    if (flow.decided) continue;
    const curve = state.curves.get(mint);
    if (curve === undefined || curve.complete) {
      flow.decided = true;
      continue;
    }
    if (state.slot - flow.createdSlot > MAX_COIN_AGE_SLOTS) {
      flow.decided = true; // too old: its early move is over
      continue;
    }
    if (flow.trades < MIN_TRADES) continue;
    // Buys must dominate sells by MIN_BUY_DOMINANCE (integer math: a/b
    // compared as a*10 < b*15, so no float is ever trusted for the gate).
    const dominanceNum = BigInt(Math.round(MIN_BUY_DOMINANCE * 10));
    if (flow.buySol * 10n < flow.sellSol * dominanceNum) continue;
    const now = priceOf(curve.virtual_quote_reserves, curve.virtual_token_reserves);
    if (now <= 0 || flow.firstPrice <= 0) continue;
    const runUp = now / flow.firstPrice;
    if (runUp < MIN_RUN_UP || runUp > MAX_RUN_UP) continue;
    const cap = state.maxBuyLamports(mint);
    if (cap < MIN_CAP_LAMPORTS) continue;
    if (state.positions.has(mint) || hasPendingBuy(state, mint)) {
      flow.decided = true;
      continue;
    }
    flow.decided = true; // one decision per coin, win or lose
    const amount = cap < STAKE_LAMPORTS ? cap : STAKE_LAMPORTS;
    if (free < amount + txFee) continue;
    orders.push({ side: 'buy', mint, quote_lamports: amount, max_slippage_bps: BUY_SLIPPAGE_BPS });
    free -= amount + txFee;
    slots -= 1;
    buysSent += 1;
  }

  // Prune dead flow records so the map stays small over a 6-hour window.
  if (flows.size > 20000) {
    for (const [mint, flow] of flows) {
      if (flow.decided && state.slot - flow.createdSlot > MAX_COIN_AGE_SLOTS) flows.delete(mint);
    }
  }
  return orders;
}

await runBot({
  onBatch(state, batch) {
    // Fail-safe: one bad batch must never kill the whole run. If deciding
    // orders throws for any reason, log it and answer with no orders for
    // this batch; the replay moves on and the bot keeps trading next slot.
    try {
      return decideOrders(state, batch);
    } catch (err) {
      console.error(
        `batch ${batch.seq}: decision failed, sending no orders: ${err instanceof Error ? err.message : String(err)}`,
      );
      return [];
    }
  },

  onDone(_state, done) {
    console.error(
      `done reason=${done.reason} cash=${done.account.cash_lamports} ` +
        `open_positions=${done.account.positions.length} buys_sent=${buysSent} ` +
        `sells_sent=${sellsSent} fills_seen=${fillsSeen}`,
    );
  },
});
