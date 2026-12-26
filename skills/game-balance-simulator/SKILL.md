---
name: game-balance-simulator
description: Deterministic combat Monte Carlo simulator for metrics such as TTK, queue load, upgrade marginal gains, survival, power percentiles and strategy differences. Prefer metrics-only for project-specific design decisions; optional legacy survivor-game heuristics are configurable and not universal balance standards. Use with actual game constants for repeatable comparative simulations (游戏数值平衡, 蒙特卡洛仿真, 刷怪节奏校验).
---

# Game Balance Simulator

Measure combat models with a fixed seed and explicit input. Keep design judgment with the game designer/agent, not a universal score. The simple simulator is an approximation to gameplay; calibrate against real telemetry before treating the results as predictive.

- Prefer **metrics**: raw phase queue load, TTK, upgrades' marginal gains, survival, P90/P10 and strategy comparisons; no PASS/FAIL or composite score.
- **legacy** retains the historical survivor-game heuristics and score (not an empirical player-experience model). The +12% gain, low-pressure and pacing-reversal thresholds are illustrative defaults, not laws. Real games may intentionally have low pressure, monotonic difficulty, or subtle upgrades.
- Existing configs without `audit_mode` retain legacy behavior. Newly created configs default to metrics. Set `audit_mode` to `"metrics"` or `"legacy"`; CLI `--audit-mode` overrides it. In legacy mode optional `audit_policy` keys are `jnd_threshold` (fraction, default .12), `empty_rho` (default .25), `reversal_delta` (default .03), and `min_reversals` (default 1; zero permits monotonic curves). `--jnd-threshold` overrides the config. Other legacy composite score weights remain illustrative.

## CLI

```bash
SCRIPT="skills/game-balance-simulator/scripts/balance_sim.py"
python3 "$SCRIPT" init-template --output ./balance_config.json
python3 "$SCRIPT" audit --config ./balance_config.json --output-dir ./balance_out --runs 600 --audit-mode metrics
# Optional, explicit historical heuristic reference:
python3 "$SCRIPT" audit --config ./balance_config.json --output-dir ./legacy_out --audit-mode legacy --jnd-threshold 0.12
python3 "$SCRIPT" self-test
```

Outputs JSON, Markdown and optional PNG dashboard. Metrics mode has null composite score and `NOT_EVALUATED` verdict, while retaining the numerical observations. Self-tests compare identical seeded metrics across modes and custom thresholds.

Use real exported constants, not hand-maintained copies. Keep assumptions explicit, include representative builds, and measure actual outcomes; do not force the game toward the illustrative preset. See [skill lifecycle policy](../../docs/skill-management.md).
