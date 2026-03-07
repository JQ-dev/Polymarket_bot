# Polymarket LMSR Trading Bot

Automated trading bot for [Polymarket](https://polymarket.com) prediction markets using **Logarithmic Market Scoring Rule (LMSR)** pricing analysis, **real-time Bayesian signal processing**, and **fractional Kelly criterion** position sizing.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Bot Decision Loop                     │
│                                                          │
│  1. Data Ingestion ──► 2. Bayesian Update ──► 3. LMSR   │
│     (API/CLOB)           (log-space)          Compare   │
│                                                  │       │
│                    5. Order Execution ◄── 4. Kelly Size  │
└─────────────────────────────────────────────────────────┘
```

### Core Modules

| Module | Description |
|--------|-------------|
| `lmsr.py` | LMSR cost function, softmax prices, trade cost, inefficiency detection |
| `bayesian.py` | Sequential Bayesian updating in log-space with optional evidence decay |
| `sizing.py` | Expected value calculation, Kelly criterion with safety guardrails |
| `polymarket_client.py` | Polymarket CLOB API wrapper (orders, market data, positions) |
| `bot.py` | Agent decision architecture orchestrating the full pipeline |
| `config.py` | Configuration from environment variables and CLI |
| `main.py` | CLI entry point |

## Key Equations

**LMSR Cost Function** (Hanson 2003):
```
C(q) = b · ln(Σ exp(qᵢ / b))
```

**Softmax Price**:
```
pᵢ(q) = exp(qᵢ / b) / Σ exp(qⱼ / b)
```

**Sequential Bayesian Update** (log-space):
```
log P(H|D) = log P(H) + Σ log P(Dₖ|H) - log Z
```

**Expected Value**:
```
EV = p̂ - p
```

**Kelly Criterion**:
```
f* = (p̂ - p) / (1 - p)
```

## Setup

```bash
# Install dependencies
pip install -e ".[dev]"

# Copy and configure environment
cp .env.example .env
# Edit .env with your Polymarket API credentials

# Run tests
pytest
```

## Usage

```bash
# Dry run (simulated orders) on a market
lmsr-bot --market <condition_id> --dry-run

# Live trading with quarter Kelly (recommended)
lmsr-bot --market <condition_id> --kelly 0.25 --bankroll 500

# Multiple markets with custom parameters
lmsr-bot \
  --market 0xaaa...111 \
  --market 0xbbb...222 \
  --kelly 0.25 \
  --max-position 50 \
  --max-daily-loss 100 \
  --min-edge 0.05 \
  --poll-interval 10
```

### CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--market` | required | Condition ID (repeatable) |
| `--dry-run` | `true` | Simulate without submitting orders |
| `--kelly` | `0.25` | Kelly fraction (NEVER use 1.0 on fast markets) |
| `--bankroll` | `100` | Available USDC |
| `--max-position` | `100` | Max position size (USDC) |
| `--max-daily-loss` | `50` | Daily loss limit (USDC) |
| `--min-edge` | `0.03` | Minimum EV to trade |
| `--poll-interval` | `5.0` | Seconds between cycles |
| `--liquidity-b` | `100000` | LMSR liquidity parameter |

## Safety Features

- **Fractional Kelly**: Default quarter-Kelly to reduce variance
- **Daily loss limits**: Automatic shutdown when daily loss threshold hit
- **Probability filters**: Ignores extreme probabilities (< 5% or > 95%)
- **Minimum edge**: Won't trade unless EV exceeds threshold
- **Dry-run mode**: Enabled by default — must explicitly disable for live trading
- **Max position cap**: Hard limit on any single position

## Risk Warning

This software is for educational and research purposes. Trading on prediction markets involves risk of loss. Always use dry-run mode first, start with small positions, and never risk more than you can afford to lose.
