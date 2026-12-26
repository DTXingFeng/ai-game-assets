#!/usr/bin/env python3
"""
Game Balance Simulator & Numerical Auditor (`game-balance-simulator`)

Deterministic pure-Python numerical balance auditing and N-run Monte Carlo build
simulation grounded in:
  1. Queueing Theory Steady-State (rho = lambda / mu < 1.0) & TTK anchoring
  2. Upgrade marginal gain (optional 12% illustrative JND heuristic)
  3. Pressure-curve reversals (optional pacing heuristic)
  4. Same-Source N-Run Monte Carlo Simulation (e.g., 600 runs) measuring:
     - Composite Balance Score (0-100)
     - Luck Variance Ratio (P90 / P10)
     - Strategy Differentiation (Greedy / Random)
     - 16-bin pressure timeline, TTK curve, and per-phase survival rate

Zero mandatory third-party dependencies (optional matplotlib for PNG dashboard).
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import statistics
import sys
import tempfile
from typing import Any, Dict, List, Optional, Tuple


def default_balance_template() -> Dict[str, Any]:
    """Return a simulator-calibrated 15-minute (900s) 6-phase roguelike balance config."""
    return {
        "game_name": "Demo Survivor 15m",
        "duration_sec": 900,
        "draft_choices": 3,
        "player": {
            "base_damage": 18.0,
            "attack_rate": 1.6,
            "crit_chance": 0.15,
            "crit_mult": 1.85,
            "aoe_targets": 1.35,
            "max_hp": 140.0,
            "armor": 0.05,
            "clear_efficiency": 0.88,
        },
        "draft_schedule_sec": [45, 105, 175, 250, 320, 405, 495, 590, 690, 790],
        "awakening_events": [
            {"time_sec": 284, "name": "First Weapon Awakening", "dps_multiplier": 1.56}
        ],
        "phases": [
            {
                "id": "P1",
                "name": "Opening Wave",
                "start_sec": 0,
                "end_sec": 120,
                "spawn_rate": 0.48,
                "enemy_hp": 44.0,
                "enemy_dps": 3.5,
                "target_ttk_sec": 1.30,
                "target_rho_min": 0.40,
                "target_rho_max": 0.72,
            },
            {
                "id": "P2",
                "name": "Elite Pressure",
                "start_sec": 120,
                "end_sec": 270,
                "spawn_rate": 0.62,
                "enemy_hp": 96.0,
                "enemy_dps": 5.5,
                "target_ttk_sec": 1.80,
                "target_rho_min": 0.60,
                "target_rho_max": 0.88,
            },
            {
                "id": "P3",
                "name": "First Awakening Power Window",
                "start_sec": 270,
                "end_sec": 420,
                "spawn_rate": 1.10,
                "enemy_hp": 145.0,
                "enemy_dps": 7.0,
                "target_ttk_sec": 1.25,
                "target_rho_min": 0.42,
                "target_rho_max": 0.74,
            },
            {
                "id": "P4",
                "name": "Midgame Gatekeeper Check",
                "start_sec": 420,
                "end_sec": 600,
                "spawn_rate": 1.35,
                "enemy_hp": 380.0,
                "enemy_dps": 9.5,
                "target_ttk_sec": 2.10,
                "target_rho_min": 0.66,
                "target_rho_max": 0.92,
                "mini_boss_hp": 2400.0,
                "mini_boss_target_ttk_sec": 13.7,
            },
            {
                "id": "P5",
                "name": "Late Swarm Escalation",
                "start_sec": 600,
                "end_sec": 780,
                "spawn_rate": 1.70,
                "enemy_hp": 470.0,
                "enemy_dps": 12.0,
                "target_ttk_sec": 1.75,
                "target_rho_min": 0.58,
                "target_rho_max": 0.88,
            },
            {
                "id": "P6",
                "name": "Final Climax & Boss",
                "start_sec": 780,
                "end_sec": 900,
                "spawn_rate": 2.25,
                "enemy_hp": 720.0,
                "enemy_dps": 15.0,
                "target_ttk_sec": 2.00,
                "target_rho_min": 0.68,
                "target_rho_max": 0.96,
                "boss_hp": 16500.0,
                "boss_target_ttk_sec": 52.0,
            },
        ],
        "upgrades": [
            {"id": "dmg_heavy", "name": "Heavy Caliber", "stat": "damage", "op": "mul", "value": 1.22, "weight": 1.0, "tag": "burst"},
            {"id": "rate_rapid", "name": "Rapid Loader", "stat": "attack_rate", "op": "mul", "value": 1.21, "weight": 1.0, "tag": "rapid"},
            {"id": "aoe_pierce", "name": "Piercing Volley", "stat": "aoe_targets", "op": "mul", "value": 1.23, "weight": 0.95, "tag": "swarm"},
            {
                "id": "crit_edge",
                "name": "Keen Edge",
                "effects": [
                    {"stat": "crit_chance", "op": "add", "value": 0.16},
                    {"stat": "damage", "op": "mul", "value": 1.12},
                ],
                "weight": 0.9,
                "tag": "crit",
            },
            {
                "id": "crit_amp",
                "name": "Executioner",
                "effects": [
                    {"stat": "crit_mult", "op": "mul", "value": 1.32},
                    {"stat": "damage", "op": "mul", "value": 1.13},
                ],
                "weight": 0.85,
                "tag": "crit",
            },
            {"id": "dmg_surge", "name": "Overcharge Core", "stat": "damage", "op": "mul", "value": 1.24, "weight": 0.85, "tag": "burst"},
            {"id": "rate_frenzy", "name": "Clockwork Trigger", "stat": "attack_rate", "op": "mul", "value": 1.22, "weight": 0.85, "tag": "rapid"},
            {
                "id": "hp_plate",
                "name": "Spiked Hull",
                "effects": [
                    {"stat": "max_hp", "op": "mul", "value": 1.30},
                    {"stat": "damage", "op": "mul", "value": 1.14},
                ],
                "weight": 0.75,
                "tag": "tank",
            },
            {
                "id": "armor_guard",
                "name": "Aegis Counter",
                "effects": [
                    {"stat": "armor", "op": "add", "value": 0.14},
                    {"stat": "attack_rate", "op": "mul", "value": 1.14},
                ],
                "weight": 0.7,
                "tag": "tank",
            },
            {"id": "aoe_nova", "name": "Shockwave Ring", "stat": "aoe_targets", "op": "mul", "value": 1.24, "weight": 0.8, "tag": "swarm"},
        ],
        "synergy_bonuses": {
            "burst": {"min_count": 2, "dps_multiplier": 1.16},
            "rapid": {"min_count": 2, "dps_multiplier": 1.15},
            "crit": {"min_count": 2, "dps_multiplier": 1.18},
            "swarm": {"min_count": 2, "dps_multiplier": 1.16},
            "tank": {"min_count": 2, "ehp_multiplier": 1.22, "dps_multiplier": 1.10},
        },
    }

def _new_state(cfg: Dict[str, Any]) -> Dict[str, Any]:
    p = cfg["player"]
    return {
        "damage": float(p.get("base_damage", 15.0)),
        "attack_rate": float(p.get("attack_rate", 1.5)),
        "crit_chance": float(p.get("crit_chance", 0.05)),
        "crit_mult": float(p.get("crit_mult", 1.5)),
        "aoe_targets": float(p.get("aoe_targets", 1.0)),
        "max_hp": float(p.get("max_hp", 100.0)),
        "armor": float(p.get("armor", 0.0)),
        "clear_efficiency": float(p.get("clear_efficiency", 0.85)),
        "awakening_mult": 1.0,
        "tags": {},
    }


def _apply_upgrade(state: Dict[str, Any], upg: Dict[str, Any]) -> Dict[str, Any]:
    nxt = dict(state)
    nxt["tags"] = dict(state["tags"])
    effects = upg.get("effects") or [{"stat": upg["stat"], "op": upg.get("op", "mul"), "value": upg["value"]}]
    for eff in effects:
        stat = eff["stat"]
        op = eff.get("op", "mul")
        val = float(eff["value"])
        if stat in nxt:
            if op == "mul":
                nxt[stat] = float(nxt[stat]) * val
            elif op == "add":
                nxt[stat] = float(nxt[stat]) + val
            if stat == "crit_chance":
                nxt[stat] = min(0.95, max(0.0, nxt[stat]))
            if stat == "armor":
                nxt[stat] = min(0.75, max(0.0, nxt[stat]))
    tag = upg.get("tag")
    if tag:
        nxt["tags"][tag] = nxt["tags"].get(tag, 0) + 1
    return nxt


def _compute_metrics(state: Dict[str, Any], cfg: Dict[str, Any]) -> Dict[str, float]:
    synergies = cfg.get("synergy_bonuses", {})
    syn_dps = 1.0
    syn_ehp = 1.0
    for tag, count in state["tags"].items():
        rule = synergies.get(tag)
        if rule and count >= int(rule.get("min_count", 2)):
            stacks = count - int(rule.get("min_count", 2)) + 1
            syn_dps *= float(rule.get("dps_multiplier", 1.0)) ** min(stacks, 2)
            syn_ehp *= float(rule.get("ehp_multiplier", 1.0)) ** min(stacks, 2)

    crit_factor = 1.0 + state["crit_chance"] * max(0.0, state["crit_mult"] - 1.0)
    single_dps = state["damage"] * state["attack_rate"] * crit_factor * state["awakening_mult"] * syn_dps
    clear_dps = single_dps * state["aoe_targets"] * state["clear_efficiency"]
    ehp = (state["max_hp"] / max(0.25, 1.0 - state["armor"])) * syn_ehp
    # Effective combined combat power (weighted geometric mean of clear DPS and survivability)
    power = (clear_dps ** 0.78) * (ehp ** 0.22)
    return {
        "single_dps": single_dps,
        "clear_dps": clear_dps,
        "ehp": ehp,
        "power": power,
    }


def audit_weber_jnd(cfg: Dict[str, Any], jnd_threshold: float = 0.12) -> Dict[str, Any]:
    """Audit every upgrade card against Weber-Fechner Just-Noticeable Difference (>= +12%)."""
    base_early = _new_state(cfg)
    # Construct representative mid and late baseline states
    base_mid = dict(base_early)
    base_mid["damage"] *= 1.6
    base_mid["attack_rate"] *= 1.4
    base_mid["crit_chance"] = min(0.45, base_mid["crit_chance"] + 0.15)
    base_mid["tags"] = {}

    base_late = dict(base_early)
    base_late["damage"] *= 2.8
    base_late["attack_rate"] *= 2.0
    base_late["aoe_targets"] *= 1.7
    base_late["crit_chance"] = min(0.65, base_late["crit_chance"] + 0.28)
    base_late["tags"] = {}

    cards_report: List[Dict[str, Any]] = []
    below_jnd: List[str] = []
    overpowered: List[str] = []

    for upg in cfg.get("upgrades", []):
        gains = {}
        for label, st in (("early", base_early), ("mid", base_mid), ("late", base_late)):
            p0 = _compute_metrics(st, cfg)["power"]
            p1 = _compute_metrics(_apply_upgrade(st, upg), cfg)["power"]
            gains[label] = (p1 - p0) / max(p0, 1e-9)

        mean_gain = (gains["early"] + gains["mid"] + gains["late"]) / 3.0
        status = "OK"
        if gains["early"] < jnd_threshold and gains["mid"] < jnd_threshold:
            status = "BELOW_JND"
            below_jnd.append(upg["id"])
        elif mean_gain > 0.65:
            status = "OUTLIER_HIGH"
            overpowered.append(upg["id"])

        cards_report.append(
            {
                "id": upg["id"],
                "name": upg.get("name", upg["id"]),
                "early_gain_pct": round(gains["early"] * 100.0, 2),
                "mid_gain_pct": round(gains["mid"] * 100.0, 2),
                "late_gain_pct": round(gains["late"] * 100.0, 2),
                "mean_gain_pct": round(mean_gain * 100.0, 2),
                "status": status,
            }
        )

    total = max(1, len(cards_report))
    pass_rate = (total - len(below_jnd)) / total
    return {
        "jnd_threshold_pct": round(jnd_threshold * 100.0, 2),
        "total_upgrades": len(cards_report),
        "below_jnd_ids": below_jnd,
        "overpowered_ids": overpowered,
        "pass_rate": round(pass_rate, 4),
        "cards": cards_report,
    }


def _simulate_single_run(
    cfg: Dict[str, Any],
    rng: random.Random,
    policy: str = "random",
) -> Dict[str, Any]:
    """Simulate one full run across all phases under a given draft policy."""
    duration = int(cfg.get("duration_sec", 900))
    draft_times = sorted(int(t) for t in cfg.get("draft_schedule_sec", []))
    draft_choices = int(cfg.get("draft_choices", 3))
    upgrades = cfg.get("upgrades", [])
    weights = [float(u.get("weight", 1.0)) for u in upgrades]
    awakenings = sorted(cfg.get("awakening_events", []), key=lambda a: int(a["time_sec"]))

    state = _new_state(cfg)
    draft_idx = 0
    awake_idx = 0
    n_bins = 16
    bin_dt = duration / n_bins
    bin_rhos: List[List[float]] = [[] for _ in range(n_bins)]

    phases = cfg.get("phases", [])
    phase_stats: Dict[str, Dict[str, float]] = {}
    survived = True
    death_time = float(duration)
    hp_pool = state["max_hp"]
    one_shot_samples = 0
    total_samples = 0

    step_sec = 5
    for t in range(0, duration, step_sec):
        while awake_idx < len(awakenings) and t >= int(awakenings[awake_idx]["time_sec"]):
            state["awakening_mult"] *= float(awakenings[awake_idx].get("dps_multiplier", 1.0))
            awake_idx += 1

        while draft_idx < len(draft_times) and t >= draft_times[draft_idx]:
            if upgrades:
                k = min(draft_choices, len(upgrades))
                pool = rng.choices(upgrades, weights=weights, k=k)
                if policy == "greedy":
                    picked = max(pool, key=lambda u: _compute_metrics(_apply_upgrade(state, u), cfg)["power"])
                elif policy == "suboptimal":
                    picked = min(pool, key=lambda u: _compute_metrics(_apply_upgrade(state, u), cfg)["power"])
                else:
                    picked = rng.choice(pool)
                old_max = state["max_hp"]
                state = _apply_upgrade(state, picked)
                hp_pool = min(state["max_hp"], hp_pool + max(0.0, state["max_hp"] - old_max) + state["max_hp"] * 0.08)
            draft_idx += 1

        # Locate active phase
        phase = phases[-1]
        for ph in phases:
            if int(ph["start_sec"]) <= t < int(ph["end_sec"]):
                phase = ph
                break

        m = _compute_metrics(state, cfg)
        enemy_hp = float(phase["enemy_hp"])
        lam = float(phase["spawn_rate"])
        mu = m["clear_dps"] / max(enemy_hp, 1e-6)
        rho = lam / max(mu, 1e-6)
        ttk = enemy_hp / max(m["single_dps"], 1e-6)

        total_samples += 1
        if state["damage"] >= enemy_hp:
            one_shot_samples += 1

        # Record in 16-bin timeline
        b_idx = min(n_bins - 1, int(t / bin_dt))
        bin_rhos[b_idx].append(rho)

        # Accumulate phase stats
        pid = phase["id"]
        ps = phase_stats.setdefault(pid, {"rho_sum": 0.0, "ttk_sum": 0.0, "n": 0.0})
        ps["rho_sum"] += rho
        ps["ttk_sum"] += ttk
        ps["n"] += 1.0

        # Queue overflow damage model: when rho > 0.92, excess enemies leak through and deal DPS
        if rho > 0.92:
            overflow_enemies = (rho - 0.92) * lam * step_sec * 3.0
            dmg_taken = overflow_enemies * float(phase.get("enemy_dps", 10.0)) * (1.0 - state["armor"])
            hp_pool -= dmg_taken
            if hp_pool <= 0.0 and survived:
                survived = False
                death_time = float(t)
                break
        else:
            # Gentle out-of-overflow sustain recovery
            hp_pool = min(state["max_hp"], hp_pool + state["max_hp"] * 0.015)

    final_m = _compute_metrics(state, cfg)
    boss_ttk = None
    if phases and phases[-1].get("boss_hp"):
        boss_ttk = float(phases[-1]["boss_hp"]) / max(final_m["single_dps"], 1e-6)

    return {
        "survived": survived,
        "death_time": death_time,
        "final_power": final_m["power"],
        "final_clear_dps": final_m["clear_dps"],
        "boss_ttk": boss_ttk,
        "one_shot_rate": one_shot_samples / max(1, total_samples),
        "bin_rhos": [sum(b) / len(b) if b else 0.0 for b in bin_rhos],
        "phase_means": {
            pid: {"rho": v["rho_sum"] / v["n"], "ttk": v["ttk_sum"] / v["n"]}
            for pid, v in phase_stats.items()
        },
    }


def _percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = (len(s) - 1) * p
    lo = int(math.floor(idx))
    hi = min(len(s) - 1, int(math.ceil(idx)))
    if lo == hi:
        return s[lo]
    return s[lo] + (s[hi] - s[lo]) * (idx - lo)


def audit_balance(
    cfg: Dict[str, Any],
    runs: int = 600,
    jnd_threshold: Optional[float] = None,
    seed: int = 42,
    audit_mode: Optional[str] = None,
) -> Dict[str, Any]:
    # Existing configurations retain the historical verdict; new agents should
    # request metrics, which does not mistake game-design hypotheses for QA.
    mode = audit_mode if audit_mode is not None else cfg.get("audit_mode", "legacy")
    if mode not in ("metrics", "legacy"):
        raise ValueError("audit_mode must be metrics or legacy")
    policy = cfg.get("audit_policy", {})
    if not isinstance(policy, dict):
        raise ValueError("audit_policy must be an object")
    jnd_threshold = float(policy.get("jnd_threshold", 0.12) if jnd_threshold is None else jnd_threshold)
    empty_rho = float(policy.get("empty_rho", 0.25))
    reversal_delta = float(policy.get("reversal_delta", 0.03))
    min_reversals = policy.get("min_reversals", 1)
    if (not math.isfinite(jnd_threshold) or jnd_threshold < 0 or
        not math.isfinite(empty_rho) or not 0 <= empty_rho < 1 or
        not math.isfinite(reversal_delta) or reversal_delta < 0 or
        type(min_reversals) is not int or min_reversals < 0):
        raise ValueError("Invalid audit_policy thresholds")
    rng = random.Random(seed)
    jnd = audit_weber_jnd(cfg, jnd_threshold=jnd_threshold)

    # Run N Monte Carlo simulations: 50% random, 35% greedy, 15% suboptimal (minimum 20 each)
    n_random = max(20, int(round(runs * 0.50)))
    n_greedy = max(20, int(round(runs * 0.35)))
    n_subopt = max(20, runs - n_random - n_greedy)

    rand_runs = [_simulate_single_run(cfg, rng, "random") for _ in range(n_random)]
    greedy_runs = [_simulate_single_run(cfg, rng, "greedy") for _ in range(n_greedy)]
    sub_runs = [_simulate_single_run(cfg, rng, "suboptimal") for _ in range(n_subopt)]

    rand_powers = [r["final_power"] for r in rand_runs]
    greedy_powers = [r["final_power"] for r in greedy_runs]
    sub_powers = [r["final_power"] for r in sub_runs]

    p10 = _percentile(rand_powers, 0.10)
    p50 = _percentile(rand_powers, 0.50)
    p90 = _percentile(rand_powers, 0.90)
    luck_ratio = p90 / max(p10, 1e-6)
    strategy_diff = (statistics.mean(greedy_powers) / max(statistics.mean(sub_powers), 1e-6))

    # Aggregate 16-bin pressure curve (across random + greedy typical player runs)
    typical_runs = rand_runs + greedy_runs
    bins_16 = [
        round(statistics.mean([r["bin_rhos"][i] for r in typical_runs]), 3)
        for i in range(16)
    ]

    # Phase-by-phase queueing steady-state & TTK check
    phase_audit: List[Dict[str, Any]] = []
    issues: List[Dict[str, Any]] = []
    phase_rhos: List[float] = []

    for ph in cfg.get("phases", []):
        pid = ph["id"]
        rhos = [r["phase_means"][pid]["rho"] for r in typical_runs if pid in r["phase_means"]]
        ttks = [r["phase_means"][pid]["ttk"] for r in typical_runs if pid in r["phase_means"]]
        mean_rho = statistics.mean(rhos) if rhos else 0.0
        mean_ttk = statistics.mean(ttks) if ttks else 0.0
        phase_rhos.append(mean_rho)

        rmin = float(ph.get("target_rho_min", 0.35))
        rmax = float(ph.get("target_rho_max", 0.95))
        status = "OK"
        if mean_rho < empty_rho:
            status = "EMPTY_SCREEN"
            issues.append(
                {
                    "code": "EMPTY_SCREEN",
                    "phase": pid,
                    "detail": f"{pid} mean rho={mean_rho:.2f} (below configured {empty_rho:.2f}): review if low pressure is intentional.",
                }
            )
        elif mean_rho >= 1.0:
            status = "SWARM_OVERFLOW"
            issues.append(
                {
                    "code": "SWARM_OVERFLOW",
                    "phase": pid,
                    "detail": f"{pid} mean rho={mean_rho:.2f} (>=1.0): spawn rate exceeds kill throughput.",
                }
            )
        elif mean_rho < rmin or mean_rho > rmax:
            status = "OUT_OF_BAND"
            issues.append(
                {
                    "code": "RHO_OUT_OF_BAND",
                    "phase": pid,
                    "detail": f"{pid} mean rho={mean_rho:.2f} outside target [{rmin:.2f}, {rmax:.2f}].",
                }
            )

        phase_audit.append(
            {
                "id": pid,
                "name": ph.get("name", pid),
                "mean_rho": round(mean_rho, 3),
                "target_rho_band": [rmin, rmax],
                "mean_ttk_sec": round(mean_ttk, 3),
                "target_ttk_sec": ph.get("target_ttk_sec"),
                "status": status,
            }
        )

    # Valve Flow Sawtooth check: count direction reversals in phase_rhos
    reversals = 0
    for i in range(1, len(phase_rhos) - 1):
        d1 = phase_rhos[i] - phase_rhos[i - 1]
        d2 = phase_rhos[i + 1] - phase_rhos[i]
        if (d1 > reversal_delta and d2 < -reversal_delta) or (d1 < -reversal_delta and d2 > reversal_delta):
            reversals += 1
    sawtooth_ok = reversals >= min_reversals if len(phase_rhos) >= 3 else True
    if not sawtooth_ok:
        issues.append(
            {
                "code": "FLAT_OR_MONOTONIC_PACING",
                "phase": "ALL",
                "detail": "Pressure curve did not meet the configured reversal target; review the intended pacing.",
            }
        )

    for cid in jnd["below_jnd_ids"]:
        issues.append(
            {
                "code": "BELOW_JND",
                "phase": "UPGRADES",
                "detail": f"Upgrade '{cid}' delivers < {jnd['jnd_threshold_pct']}% effective combat power under the configured heuristic; perceptibility requires playtesting.",
            }
        )

    # Composite Balance Score (0-100)
    ok_phases = sum(1 for p in phase_audit if p["status"] == "OK")
    queue_score = 35.0 * (ok_phases / max(1, len(phase_audit)))
    jnd_score = 25.0 * jnd["pass_rate"]
    sawtooth_score = 15.0 if sawtooth_ok else 5.0
    # Ideal luck ratio P90/P10 in [1.3, 3.2], ideal strategy_diff >= 1.35
    luck_score = 12.5 if 1.25 <= luck_ratio <= 3.5 else max(2.0, 12.5 - abs(luck_ratio - 2.2) * 3.0)
    strat_score = 12.5 if strategy_diff >= 1.35 else max(2.0, 12.5 * (strategy_diff / 1.35))
    composite_score = round(min(100.0, queue_score + jnd_score + sawtooth_score + luck_score + strat_score), 1)

    boss_ttks = [r["boss_ttk"] for r in typical_runs if r["boss_ttk"] is not None]
    report = {
        "game_name": cfg.get("game_name", "Unnamed Game"),
        "total_simulated_runs": n_random + n_greedy + n_subopt,
        "composite_score": composite_score,
        "verdict": "PASS" if composite_score >= 78.0 and not any(i["code"] in ("SWARM_OVERFLOW", "EMPTY_SCREEN") for i in issues) else "WARN" if composite_score >= 55.0 else "FAIL",
        "monte_carlo_summary": {
            "random_survival_rate": round(sum(1 for r in rand_runs if r["survived"]) / n_random, 3),
            "greedy_survival_rate": round(sum(1 for r in greedy_runs if r["survived"]) / n_greedy, 3),
            "suboptimal_survival_rate": round(sum(1 for r in sub_runs if r["survived"]) / n_subopt, 3),
            "random_power_p10": round(p10, 2),
            "random_power_p50": round(p50, 2),
            "random_power_p90": round(p90, 2),
            "luck_variance_p90_p10": round(luck_ratio, 3),
            "strategy_differentiation": round(strategy_diff, 3),
            "mean_one_shot_rate": round(statistics.mean([r["one_shot_rate"] for r in typical_runs]), 3),
            "mean_boss_ttk_sec": round(statistics.mean(boss_ttks), 2) if boss_ttks else None,
            "pressure_timeline_16bin": bins_16,
        },
        "weber_jnd_audit": jnd,
        "queueing_phase_audit": phase_audit,
        "sawtooth_reversals": reversals,
        "sawtooth_ok": sawtooth_ok,
        "issues": issues,
    }
    report["audit_mode"] = mode
    report["audit_policy"] = {
        "jnd_threshold": jnd_threshold, "empty_rho": empty_rho,
        "reversal_delta": reversal_delta, "min_reversals": min_reversals,
        "note": "Illustrative survivor-game thresholds, not validated player perception or universal QA.",
    }
    if mode == "metrics":
        report["composite_score"] = None
        report["verdict"] = "NOT_EVALUATED"
        report["issues"] = []
        report["sawtooth_ok"] = None
        jnd["below_jnd_ids"] = []
        jnd["overpowered_ids"] = []
        jnd["pass_rate"] = None
        for row in jnd["cards"] + phase_audit:
            row["status"] = "NOT_EVALUATED"
    return report


def _render_markdown_summary(report: Dict[str, Any]) -> str:
    mc = report["monte_carlo_summary"]
    metrics_only = report.get("audit_mode") == "metrics"
    score_text = "not evaluated" if metrics_only else str(report["composite_score"]) + " / 100 (legacy heuristic)"
    pacing_text = "not evaluated" if metrics_only else ("OK" if report["sawtooth_ok"] else "WARN")
    lines = [
        f"# Balance Audit Report: {report['game_name']}",
        "",
        f"- **Verdict**: `{report['verdict']}` (Composite Score: **{score_text}**)",
        f"- **Simulated Runs**: {report['total_simulated_runs']} (Random Survival: `{mc['random_survival_rate']*100:.1f}%`, Greedy Survival: `{mc['greedy_survival_rate']*100:.1f}%`)",
        f"- **Luck Variance (P90/P10)**: `{mc['luck_variance_p90_p10']}x` | **Strategy Differentiation**: `{mc['strategy_differentiation']}x`",
        f"- **Pressure reversals**: `{pacing_text}` ({report['sawtooth_reversals']} reversals)",
        "",
        "## Phase Queueing Steady-State (rho = lambda / mu)",
        "",
        "| Phase | Mean rho | Target Band | Mean TTK (s) | Status |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for p in report["queueing_phase_audit"]:
        lines.append(
            f"| {p['id']} {p['name']} | {p['mean_rho']:.3f} | [{p['target_rho_band'][0]:.2f}, {p['target_rho_band'][1]:.2f}] | {p['mean_ttk_sec']:.2f} | {p['status']} |"
        )
    lines.extend(
        [
            "",
            ("## Upgrade marginal gains (no judgment)" if metrics_only else f"## Upgrade audit (illustrative threshold +{report['weber_jnd_audit']['jnd_threshold_pct']}%)"),
            "",
            "| Upgrade | Early % | Mid % | Late % | Status |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )
    for c in report["weber_jnd_audit"]["cards"]:
        lines.append(
            f"| {c['name']} (`{c['id']}`) | +{c['early_gain_pct']:.1f}% | +{c['mid_gain_pct']:.1f}% | +{c['late_gain_pct']:.1f}% | {c['status']} |"
        )
    if report["issues"]:
        lines.extend(["", "## Detected Issues", ""])
        for iss in report["issues"]:
            lines.append(f"- **[{iss['code']}]** ({iss['phase']}): {iss['detail']}")
    return "\n".join(lines) + "\n"


def _try_save_dashboard_png(report: Dict[str, Any], out_png: pathlib.Path) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=130)
    bins = report["monte_carlo_summary"]["pressure_timeline_16bin"]
    ax1.plot(range(1, len(bins) + 1), bins, marker="o", linewidth=2, color="#f97316", label="Mean rho (lambda/mu)")
    ax1.axhline(1.0, color="#ef4444", linestyle="--", linewidth=1.2, label="Overflow (rho=1.0)")
    if report.get("audit_mode") != "metrics":
        empty_rho = report["audit_policy"]["empty_rho"]
        ax1.axhline(empty_rho, color="#3b82f6", linestyle=":", linewidth=1.2, label=f"Low pressure threshold ({empty_rho:g})")
    ax1.set_title("16-Bin Pressure Curve")
    ax1.set_xlabel("Time Bin (1..16)")
    ax1.set_ylabel("Queue Load rho")
    ax1.set_ylim(0, max(1.25, max(bins) * 1.15))
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)

    cards = report["weber_jnd_audit"]["cards"]
    names = [c["id"] for c in cards]
    gains = [c["mean_gain_pct"] for c in cards]
    jnd_pct = report["weber_jnd_audit"]["jnd_threshold_pct"]
    colors = ["#ef4444" if c["status"] == "BELOW_JND" else "#10b981" for c in cards]
    ax2.barh(names, gains, color=colors)
    if report.get("audit_mode") != "metrics":
        ax2.axvline(jnd_pct, color="#f59e0b", linestyle="--", linewidth=1.4, label=f"Configured gain +{jnd_pct}%")
    ax2.set_title("Upgrade Power Gain (%)")
    ax2.set_xlabel("Mean Effective Power Gain (%)")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(fontsize=8)

    plt.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)
    return True


def cmd_self_test() -> None:
    # 1. Verify tuned 15-min 6-phase config passes with strong score & strategy differentiation
    good_cfg = default_balance_template()
    good_report = audit_balance(good_cfg, runs=600, jnd_threshold=0.12, seed=42)
    assert good_report["total_simulated_runs"] == 600
    assert good_report["composite_score"] >= 75.0, f"Tuned config scored too low: {good_report['composite_score']}"
    assert good_report["sawtooth_ok"] is True, "Expected sawtooth peak/valley pacing in tuned config"
    assert good_report["monte_carlo_summary"]["strategy_differentiation"] > 1.2
    assert len(good_report["weber_jnd_audit"]["below_jnd_ids"]) == 0

    # 2. Verify broken naive AI config catches BELOW_JND + SWARM_OVERFLOW
    bad_cfg = default_balance_template()
    bad_cfg["upgrades"].append(
        {"id": "tiny_speed", "name": "+3% Attack Speed", "stat": "attack_rate", "op": "mul", "value": 1.03, "weight": 2.0}
    )
    bad_cfg["phases"][0]["spawn_rate"] = 4.5  # Severe overflow in P1
    bad_report = audit_balance(bad_cfg, runs=120, jnd_threshold=0.12, seed=7)
    codes = {i["code"] for i in bad_report["issues"]}
    assert "BELOW_JND" in codes, f"Failed to flag +3% dead upgrade! codes={codes}"
    assert "SWARM_OVERFLOW" in codes, f"Failed to flag P1 overflow! codes={codes}"

    metrics = audit_balance(bad_cfg, runs=120, seed=7, audit_mode="metrics")
    assert metrics["verdict"] == "NOT_EVALUATED" and metrics["composite_score"] is None
    assert metrics["issues"] == [] and metrics["sawtooth_ok"] is None
    assert metrics["monte_carlo_summary"] == bad_report["monte_carlo_summary"]
    assert all(x["status"] == "NOT_EVALUATED" for x in metrics["weber_jnd_audit"]["cards"])
    bad_cfg["audit_policy"] = {"jnd_threshold": 0.0, "empty_rho": 0.0, "min_reversals": 0}
    custom = audit_balance(bad_cfg, runs=120, seed=7)
    assert "BELOW_JND" not in {i["code"] for i in custom["issues"]}
    assert custom["sawtooth_ok"] is True
    assert custom["monte_carlo_summary"] == bad_report["monte_carlo_summary"]

    with tempfile.TemporaryDirectory() as tmp:
        out_dir = pathlib.Path(tmp)
        (out_dir / "balance_report.json").write_text(json.dumps(good_report, indent=2), encoding="utf-8")
        (out_dir / "balance_summary.md").write_text(_render_markdown_summary(good_report), encoding="utf-8")
        _try_save_dashboard_png(good_report, out_dir / "balance_dashboard.png")

    print(
        "SELF-TEST PASSED",
        json.dumps(
            {
                "tuned_score": good_report["composite_score"],
                "luck_p90_p10": good_report["monte_carlo_summary"]["luck_variance_p90_p10"],
                "strategy_diff": good_report["monte_carlo_summary"]["strategy_differentiation"],
                "bad_detected": sorted(codes),
            }
        ),
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Game Balance Simulator: Queueing Theory + Weber-Fechner JND + Flow Sawtooth + Monte Carlo"
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init-template", help="Write a starter 15-min 6-phase balance_config.json")
    p_init.add_argument("--output", required=True)

    p_aud = sub.add_parser("audit", help="Run queueing, JND, sawtooth & N-run Monte Carlo balance audit")
    p_aud.add_argument("--config", required=True)
    p_aud.add_argument("--output-dir", required=True)
    p_aud.add_argument("--runs", type=int, default=600)
    p_aud.add_argument("--jnd-threshold", type=float, default=None, help="Override configured illustrative gain threshold")
    p_aud.add_argument("--audit-mode", choices=("metrics", "legacy"), default=None, help="Metrics without judgment or legacy survivor-game heuristic verdict")
    p_aud.add_argument("--seed", type=int, default=42)

    sub.add_parser("self-test", help="Verify tuned vs. broken balance detection")

    args = parser.parse_args()
    if args.cmd == "init-template":
        out_path = pathlib.Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        template = default_balance_template()
        template["audit_mode"] = "metrics"
        out_path.write_text(json.dumps(template, indent=2, ensure_ascii=False), encoding="utf-8")
        print(json.dumps({"status": "created", "path": str(out_path)}))
    elif args.cmd == "audit":
        cfg = json.loads(pathlib.Path(args.config).read_text(encoding="utf-8"))
        report = audit_balance(cfg, runs=args.runs, jnd_threshold=args.jnd_threshold, seed=args.seed, audit_mode=args.audit_mode)
        out_dir = pathlib.Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "balance_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        (out_dir / "balance_summary.md").write_text(_render_markdown_summary(report), encoding="utf-8")
        chart_saved = _try_save_dashboard_png(report, out_dir / "balance_dashboard.png")
        report["dashboard_png"] = str(out_dir / "balance_dashboard.png") if chart_saved else None
        print(json.dumps(report, indent=2, ensure_ascii=False))
    elif args.cmd == "self-test":
        cmd_self_test()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
