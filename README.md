# Polymarket LMSR Trading Bot

An automated trading bot for [Polymarket](https://polymarket.com) prediction markets. This bot watches markets, estimates whether prices are wrong, and places bets when it finds an edge — all while carefully managing risk so you don't blow up your account.

---

## What Does This Bot Actually Do?

Imagine you're at a sports bar and someone offers you a bet: "I'll give you 3-to-1 odds that Team A wins." You happen to know Team A's star player just recovered from an injury (news that hasn't spread yet). You think Team A actually has a 50% chance of winning, but the odds being offered imply only a 25% chance. That's a good bet — you have an **edge**.

This bot does the same thing, but on Polymarket prediction markets, and it does it automatically:

1. **Watches prices** on markets you choose
2. **Estimates the "true" probability** using incoming information (Bayesian updating)
3. **Compares its estimate to the market price** to find mispriced markets
4. **Calculates how much to bet** using a proven formula (Kelly criterion)
5. **Places the bet** (or simulates it in dry-run mode)
6. **Repeats** every few seconds

---

## The Three Big Ideas (No Math Required)

### 1. How Markets Set Prices (LMSR)

Polymarket uses a system called **LMSR** (Logarithmic Market Scoring Rule) to set prices. Think of it like this:

- Every market has a **YES** price and a **NO** price that always add up to $1.00
- If a YES share costs $0.60, the market is saying there's a **60% chance** the event happens
- When people buy YES shares, the price goes up (more demand = higher price)
- When people buy NO shares, the YES price goes down

The key insight: **the price IS the probability**. A $0.60 YES share means the crowd thinks there's a 60% chance.

The bot uses LMSR math to understand exactly how much buying/selling will move the price, so it can calculate the true cost of a trade before placing it.

### 2. Updating Beliefs With New Information (Bayesian Updating)

Imagine you start the day thinking there's a 50/50 chance of rain. Then you see dark clouds — now you think 70%. Then you check the weather radar — now 85%. Each new piece of information **updates** your belief.

The bot does this mathematically:

- It starts with a **prior belief** (initial estimate, usually 50/50)
- As new data comes in (price movements, which reflect other traders' information), it updates its estimate
- Each update makes the estimate more accurate
- Recent information matters more than old information (the bot can "forget" stale data)

This is called **Bayesian updating**, and it's simply the mathematically correct way to change your mind when you get new information.

### 3. How Much to Bet (Kelly Criterion)

This is the most important part for not going broke. Even when you find a good bet, betting too much is dangerous.

The **Kelly Criterion** answers: *"Given my edge, what percentage of my bankroll should I bet to grow my money as fast as possible without going bust?"*

Here's the intuition:
- **Bet too little** = you leave money on the table
- **Bet too much** = one bad streak wipes you out
- **Kelly** = the sweet spot that maximizes long-term growth

**The golden rule** (literally written in blue pen on the original notes): **"NEVER full Kelly on 5-minute markets!"**

Why? Because your probability estimates are never perfect. Full Kelly assumes your estimates are exactly right. They aren't. So this bot defaults to **quarter Kelly** — betting only 25% of what the pure math suggests. This is much safer and only slightly slower at growing your bankroll.

---

## How the Bot Decides to Trade

Here's the step-by-step decision process, in plain English:

```
Every few seconds, for each market you're watching:

1. CHECK THE PRICE
   "YES shares cost $0.40 right now"

2. UPDATE BELIEFS
   "Based on everything I've seen, I think the true
    probability is actually 55%"

3. CALCULATE THE EDGE
   "The market says 40%, I think 55% — that's a 15% edge"

4. IS THE EDGE BIG ENOUGH?
   "15% > my minimum threshold of 3%? YES — worth trading"

5. HOW MUCH TO BET?
   "Kelly says bet X% of my bankroll, but I'll only bet
    a quarter of that to be safe. And I'll cap it at my
    maximum position size."

6. SAFETY CHECKS
   - Am I within my daily loss limit? ✓
   - Is the probability in a reasonable range (not 99% or 1%)? ✓
   - Do I have enough bankroll? ✓

7. PLACE THE BET (or simulate it in dry-run mode)
```

---

## Project Structure

```
polymarket_lmsr_bot/
├── lmsr.py              # Understands how market prices work
├── bayesian.py           # Updates probability estimates with new data
├── sizing.py             # Decides how much to bet (Kelly criterion)
├── polymarket_client.py  # Talks to Polymarket's API to get data & place orders
├── bot.py                # The brain — runs the decision loop above
├── config.py             # All settings (from environment variables or CLI)
└── main.py               # Entry point — start the bot from here
tests/
├── test_lmsr.py          # 16 tests for market pricing math
├── test_bayesian.py      # 16 tests for belief updating
├── test_sizing.py        # 11 tests for bet sizing
└── test_bot.py           # 4 tests for the full pipeline
```

---

## Setup

### 1. Install

```bash
pip install -e ".[dev]"
```

### 2. Configure

```bash
cp .env.example .env
```

Open `.env` and fill in your Polymarket API credentials:

```env
POLYMARKET_API_KEY=your_api_key_here
POLYMARKET_API_SECRET=your_api_secret_here
POLYMARKET_API_PASSPHRASE=your_api_passphrase_here
PRIVATE_KEY=your_wallet_private_key_here
```

You get these from the [Polymarket CLOB API documentation](https://docs.polymarket.com/).

### 3. Run Tests

```bash
pytest
```

All 55 tests should pass.

---

## Usage

### Start With Dry Run (Always Do This First)

Dry run mode simulates everything without placing real orders. **Always start here.**

```bash
lmsr-bot --market <condition_id> --dry-run
```

The `condition_id` is the unique identifier for a Polymarket market. You can find it in the market's URL on Polymarket.

### Go Live (With Small Amounts)

When you're comfortable with the bot's behavior:

```bash
lmsr-bot --market <condition_id> --kelly 0.25 --bankroll 100
```

This tells the bot:
- Trade on the specified market
- Use quarter-Kelly sizing (conservative)
- Work with a $100 USDC bankroll

### Watch Multiple Markets

```bash
lmsr-bot \
  --market 0xaaa...111 \
  --market 0xbbb...222 \
  --kelly 0.25 \
  --bankroll 500 \
  --max-position 50 \
  --max-daily-loss 100
```

### All Options

| Option | Default | What It Does |
|--------|---------|-------------|
| `--market` | *(required)* | Which market to trade (use multiple times for multiple markets) |
| `--dry-run` | on | Simulate trades without real money |
| `--kelly` | `0.25` | How aggressive to bet (0.25 = conservative, 1.0 = dangerous) |
| `--bankroll` | `100` | How much USDC the bot can work with |
| `--max-position` | `100` | Biggest single bet allowed (USDC) |
| `--max-daily-loss` | `50` | Bot stops trading after losing this much in a day |
| `--min-edge` | `0.03` | Minimum edge required to place a bet (3% = 0.03) |
| `--poll-interval` | `5.0` | How often to check markets (seconds) |
| `--liquidity-b` | `100000` | How "deep" the market is (higher = harder to move the price) |

---

## Safety Features

This bot is built with safety as a priority:

| Feature | What It Does |
|---------|-------------|
| **Dry-run mode** | On by default — you have to explicitly turn it off to use real money |
| **Quarter Kelly** | Only bets 25% of the mathematically optimal amount, dramatically reducing risk |
| **Daily loss limit** | Automatically stops trading if you lose more than your daily limit |
| **Maximum position size** | Hard cap on any single bet, no matter what the math says |
| **Minimum edge filter** | Won't trade unless the edge is at least 3% (avoidstiny-edge trades eaten by fees) |
| **Probability filter** | Ignores markets with extreme prices (below 5% or above 95%), which are unpredictable |

---

## Glossary

| Term | Plain English |
|------|--------------|
| **LMSR** | The pricing formula Polymarket uses. It turns buying/selling activity into prices. |
| **Bayesian updating** | A method for updating your beliefs when you get new information. Like adjusting your rain forecast when you see clouds. |
| **Kelly criterion** | A formula that tells you the optimal bet size given your edge. Maximizes long-run growth. |
| **Edge** | The difference between what you think the true probability is and what the market says. Bigger edge = better bet. |
| **EV (Expected Value)** | On average, how much you expect to make per dollar bet. Positive EV = profitable over time. |
| **Bankroll** | Your total available trading capital. |
| **USDC** | A stablecoin (crypto dollar) used on Polymarket. 1 USDC ≈ $1. |
| **CLOB** | Central Limit Order Book — Polymarket's system for matching buyers and sellers. |
| **Posterior** | Your updated belief after seeing new data (as opposed to your "prior" — your belief before the data). |
| **Dry run** | Running the bot in simulation mode without real money. |
| **Softmax** | The math behind converting raw numbers into probabilities that add up to 100%. Used in both AI and market pricing. |
| **Fractional Kelly** | Using only a fraction (like 25%) of the full Kelly bet size. Safer but slightly slower to grow. |

---

## Risk Warning

**This software is for educational and research purposes.** Trading on prediction markets involves real risk of financial loss.

- Always start with dry-run mode
- Start with small amounts you can afford to lose
- Never use full Kelly sizing
- The bot's probability estimates are not perfect — no model is
- Past performance does not guarantee future results
- You are solely responsible for your own trading decisions
