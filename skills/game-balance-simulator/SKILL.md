---
name: game-balance-simulator
description: Deterministic pure-Python game numerical balance auditor and N-run Monte Carlo build simulator grounded in Queueing Theory steady-state load (rho = lambda / mu < 1), Weber-Fechner Law Just-Noticeable Difference (JND >= +12% effective power gain per upgrade), and Valve Flow Sawtooth pacing curves. Audits phase TTK, empty-screen vs. swarm-overflow regimes, dead/imperceptible upgrade cards, luck variance (P90/P10), and strategy differentiation (Greedy vs. Random/Suboptimal) across 600+ simulated runs, emitting JSON, Markdown, and optional PNG dashboard reports. Use when the user wants to tune or audit roguelike, survivor, RPG, SLG, or tower-defense combat numbers, check upgrade card impact, verify wave pacing curves, or run Monte Carlo balance simulations (游戏数值平衡, 蒙特卡洛仿真, 排队论稳态, 韦伯定律JND, 心流锯齿曲线, 肉鸽数值调优, 词条强度检测, 刷怪节奏校验).
---

# Game Balance Simulator

Audit and simulate game combat numbers before shipping so players never hit "empty-screen walking simulator" (`rho < 0.25`), unbeatable swarm overflow (`rho >= 1.0`), or imperceptible "+3% speed" upgrade cards.

## When to Use

- Auditing wave/stage combat balance for roguelike, survivor, action RPG, tower defense, or SLG games.
- Checking whether upgrade/card/equipment pools pass the **Weber-Fechner Law JND threshold** (`>= +12%` effective power gain so choices feel tangible).
- Verifying **Queueing Theory steady-state load** (`rho = spawn_rate / kill_rate < 1.0`) and **Valve Flow Sawtooth** alternating tension peaks and power-spike relief windows.
- Running 600-run **same-source Monte Carlo simulations** to measure luck variance (`P90 / P10`) and strategy differentiation (`Greedy / Suboptimal`).

## Core Analytical Pillars (`scripts/balance_sim.py`)

1. **Queueing Theory Steady-State (`rho = lambda / mu`)**: Compares enemy spawn rate `lambda` against player kill throughput `mu = clear_dps / enemy_hp` per phase. Flags `EMPTY_SCREEN` (`rho < 0.25`) and `SWARM_OVERFLOW` (`rho >= 1.0`).
2. **Weber-Fechner Law JND Audit (`--jnd-threshold 0.12`)**: Evaluates each upgrade's marginal effective combat power gain at early, mid, and late build states, flagging dead cards (`BELOW_JND`) and broken outliers (`OUTLIER_HIGH`).
3. **Valve Flow Sawtooth Check**: Verifies alternating pressure peaks (elite/boss checks) and power-spike valleys across the session timeline rather than flat or monotonic difficulty walls.
4. **N-Run Monte Carlo Build Simulation (`--runs 600`)**: Simulates Random, Greedy/Synergy, and Suboptimal draft policies from the same balance JSON, outputting Composite Score (0-100), `P90/P10` luck ratio, strategy differentiation, 16-bin pressure curve, `balance_report.json`, `balance_summary.md`, and optional `balance_dashboard.png`.

## CLI Usage

```bash
SCRIPT="skills/game-balance-simulator/scripts/balance_sim.py"

# 1. Generate a starter 15-minute 6-phase balance config template
python3 "$SCRIPT" init-template --output ./balance_config.json

# 2. Run full 600-run Monte Carlo balance audit + Markdown/JSON/PNG dashboard
python3 "$SCRIPT" audit \
  --config ./balance_config.json \
  --output-dir ./balance_out \
  --runs 600 \
  --jnd-threshold 0.12

# 3. Run built-in self-test (verifies tuned vs. broken balance configs)
python3 "$SCRIPT" self-test
```

## Validation

Run `python3 skills/game-balance-simulator/scripts/balance_sim.py self-test` and confirm `SELF-TEST PASSED` (verifying 600-run tuned config score, sawtooth pacing, and automatic `BELOW_JND` + `SWARM_OVERFLOW` detection on a broken config).

## Gotchas

- **Keep one single source of truth**: Export your game's real constants (e.g. from Godot `core/balance/*.gd` or Unity ScriptableObjects) into `balance_config.json` rather than maintaining hand-copied spreadsheets that drift from gameplay code.
- **Late-game JND decay**: Additive flat bonuses often pass `+12%` early but drop below `12%` late; inspect both `early_gain_pct` and `late_gain_pct` in `balance_report.json` and switch weak late cards to multiplicative or synergy-scaling effects.
