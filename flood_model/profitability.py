# ##################################################
# ## PROFITABILITY CONDITIONS OF THE POLICY LEVERS ##
# ##################################################
# Break-even conditions for the last row of the scenario summary (output.py,
# user, 2026-11-30), each with recomputed equilibria, for the variant in
# POLICY_VARIANT (default land_tax, the main simulations):
# - Public protection: infrastructure lifetime L (years) such that the cost
#   efficiency is 1, i.e. damage reduction = 3.2 bn ZAR (2021) / L a year;
# - Subsidised self-protection: sandbag cost per level c such that the cost
#   efficiency is 1; the benchmark is rerun at each c (its take-up changes
#   with c), and so is the subsidised scenario (its cost is c x levels);
# - Subsidised insurance: coverage share s such that the payouts equal the
#   cost of public protection;
# - No risk misperception: share of risks perceived k after a partly
#   effective information campaign (RM1 with risk_internaliz = k, at the
#   full campaign cost) such that the cost efficiency is 1.
# Cost efficiency = reduction of actual expected damages (contents and
# structures, all households and developers) relative to the benchmark per
# ZAR of public cost, as in output.py (ex post). Results (every point
# evaluated and the roots) go to <variant>/simulations/profitability.json.
#
# conda run -n nedum-2025 python flood_model/profitability.py [conditions]
# with conditions among pp, sp, si, rm (default: all)

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import accounting
import config
import data
import floods
import solver
import run

T0 = time.time()
VARIANT = os.environ.get("POLICY_VARIANT", "land_tax")
FOLDER = config.variant_folder(VARIANT) / "simulations"
SCEN = json.loads((FOLDER / "scenarios.json").read_text())
assert SCEN["variant"] == VARIANT and not SCEN["risk_aversion"], \
    "risk-neutral variants only"
OUT = FOLDER / "profitability.json"
CONDITIONS = sys.argv[1:] or ["pp", "sp", "si", "rm"]

# Parameters as in main.py (checked below: the benchmark is reproduced)
param = dict(config.PARAM)
param.update(SCEN["param"])
param["return_best"] = True
param["insurance_share"] = 0.79
OPTIONS = SCEN["scenarios"]["benchmark"]["options"]
param["rdp_utility_floor"] = not OPTIONS["rdp_choice"]
p, inputs = data.prepare_inputs(param)
PP_TOTAL = 3.2e9 * config.CPI[2011] / config.CPI[2021]   # 2011 rands


def solve(change=None, **par):
    """Equilibrium of the benchmark with option changes and parameters:
    total actual expected damages (rands/year), public cost, sandbag levels
    bought by settlers, exposed settlers' take-up, insurance payouts."""
    opts = {**OPTIONS, **(change or {})}
    p_s = {**p, **par}
    p_s = run.insurance_terms(p_s, inputs, opts, verbose=False)
    dmg = floods.compute_damages(inputs, opts, p_s)
    mk = solver.Markets(p_s, inputs, dmg, opts)
    out, conv = solver.solve(mk, verbose=False)
    acc = accounting.household_damages(mk, out)
    damages = float(np.nansum(acc["contents"]) + np.nansum(acc["structure"]))
    budget = out.get("budget", np.zeros(5))
    settlers = np.nansum(out["households"][2], 0)
    levels = float(np.sum(settlers
                          * np.nan_to_num(out["mask_self_protec"])))
    return {"damages": damages,
            "cost": float(budget[0] + budget[1] + budget[3] + budget[4]),
            "payouts": float(budget[1]), "levels": levels,
            "converged": bool(conv),
            "error": float(np.max(np.abs(out["error"]))),
            "land_tax": float(out["developer_tax"][4])
            if "developer_tax" in out else 0.}


def saved_damages(label):
    name = SCEN["scenarios"][label]["name"]
    return float(sum(np.nansum(np.load(FOLDER / f"initial_state_{v}_{name}"
                                              ".npy"))
                     for v in ("damages_contents", "damages_structure")))


def secant(f, x0, x1, tol, lo, hi, max_eval=8):
    """Root of f by the secant method within [lo, hi]; returns (root,
    points evaluated [(x, f(x))]); the root is interpolated between the
    two closest points of opposite signs when the iterations stop."""
    pts = [(x0, f(x0)), (x1, f(x1))]
    for _ in range(max_eval - 2):
        (xa, fa), (xb, fb) = pts[-2], pts[-1]
        if abs(fb) <= tol:
            return xb, pts
        x = xb - fb * (xb - xa) / (fb - fa) if fb != fa else (xa + xb) / 2
        x = min(max(x, lo), hi)
        pts.append((x, f(x)))
    return interpolate(pts), pts


def interpolate(pts):
    """Linear interpolation of the root between the bracketing points
    closest to it (None without a sign change)."""
    pts = sorted(pts)
    best = None
    for (xa, fa), (xb, fb) in zip(pts, pts[1:]):
        if fa == 0:
            return xa
        if fa * fb < 0:
            x = xa - fa * (xb - xa) / (fb - fa)
            if best is None or min(abs(fa), abs(fb)) < best[1]:
                best = (x, min(abs(fa), abs(fb)))
    return None if best is None else best[0]


results = json.loads(OUT.read_text()) if OUT.exists() else {}

# Benchmark check: the parameters reproduce the saved simulations
bench = solve()
D_BENCH = saved_damages("benchmark")
print(f"Benchmark damages {bench['damages'] / 1e6:.3f} M (saved "
      f"{D_BENCH / 1e6:.3f} M), max error {100 * bench['error']:.2f}% "
      f"[{time.time() - T0:.0f} s]")
assert abs(bench["damages"] / D_BENCH - 1) < 1e-6, "benchmark not reproduced"
results["benchmark"] = bench


def save():
    OUT.write_text(json.dumps(results, indent=2))


# %% Public protection: lifetime L such that damage reduction = cost

if "pp" in CONDITIONS:
    runs = {}

    def f_pp(L):
        r = solve({"public_protec": 1}, public_protection_cost=PP_TOTAL / L)
        r["efficiency"] = (D_BENCH - r["damages"]) / r["cost"]
        runs[L] = r
        print(f"  PP, lifetime {L:.3f} years: cost {r['cost'] / 1e6:.1f} M, "
              f"cut {(D_BENCH - r['damages']) / 1e6:.1f} M, efficiency "
              f"{r['efficiency']:.4f} [{time.time() - T0:.0f} s]")
        return r["efficiency"] - 1

    eff50 = (D_BENCH - saved_damages("public_protec")) / (PP_TOTAL / 50)
    L0 = 50 / eff50
    root, _ = secant(f_pp, L0, 1.05 * L0, 1e-3, 0.5, 50)
    results["public_protec"] = {
        "lifetime": root, "efficiency_50": eff50,
        "points": [{"lifetime": L, **r} for L, r in sorted(runs.items())]}
    print(f"Public protection breaks even with a lifetime of {root:.2f} "
          f"years (efficiency {eff50:.2f} at 50 years)")
    save()

# %% Subsidised self-protection: sandbag cost c with cost efficiency 1

if "sp" in CONDITIONS:
    runs = {}

    def eff_sp(c):
        if c not in runs:
            b = solve(sandbag_course_cost=c)
            s = solve({"subsid_protec": 1}, sandbag_course_cost=c)
            r = {"benchmark_damages": b["damages"],
                 "benchmark_levels": b["levels"], "damages": s["damages"],
                 "cost": s["cost"], "levels": s["levels"],
                 "efficiency": (b["damages"] - s["damages"]) / s["cost"],
                 "converged": b["converged"] and s["converged"]}
            runs[c] = r
            print(f"  SP, {c:g} ZAR/level: benchmark levels "
                  f"{b['levels']:,.0f}, subsidised {s['levels']:,.0f}, cost "
                  f"{s['cost'] / 1e6:.2f} M, cut "
                  f"{(b['damages'] - s['damages']) / 1e6:.2f} M, efficiency "
                  f"{r['efficiency']:.3f} [{time.time() - T0:.0f} s]")
        return runs[c]["efficiency"] - 1

    grid = [2, 5, 10, 15, 20, 30, 40, 50, 75, 100, 150, 250]
    for c in grid:
        eff_sp(c)
    pts = [(c, runs[c]["efficiency"] - 1) for c in grid]
    roots = []
    for (ca, fa), (cb, fb) in zip(pts, pts[1:]):
        if fa * fb < 0:                       # refine within the bracket
            root, more = secant(eff_sp, ca, cb, 2e-3, ca, cb, max_eval=6)
            roots.append(interpolate(more + [(ca, fa), (cb, fb)]) or root)
    results["subsid_protec"] = {
        "cost_per_level": roots,
        "max_efficiency": max(r["efficiency"] for r in runs.values()),
        "points": [{"cost_per_level": c, **r}
                   for c, r in sorted(runs.items())]}
    print("Subsidised self-protection breaks even at "
          + (", ".join(f"{c:.1f}" for c in roots) + " ZAR per level"
             if roots else "no sandbag cost on the grid")
          + f" (max efficiency {results['subsid_protec']['max_efficiency']:.3f})")
    save()

# %% Subsidised insurance: coverage share s with payouts = cost of PP

if "si" in CONDITIONS:
    runs = {}
    target = p["public_protection_cost"]

    def f_si(s):
        r = solve({"subsid_insur": 1}, insurance_share=s)
        r["efficiency"] = (D_BENCH - r["damages"]) / r["cost"]
        runs[s] = r
        print(f"  SI, coverage {s:.4f}: payouts {r['payouts'] / 1e6:.2f} M "
              f"(target {target / 1e6:.2f} M), efficiency "
              f"{r['efficiency']:.3f} [{time.time() - T0:.0f} s]")
        return r["cost"] / target - 1

    cost79 = SCEN["scenarios"]["subsid_insur"]["budget"][1]
    s0 = 0.79 * target / cost79
    root, _ = secant(f_si, s0, s0 - 0.03, 1e-3, 0.01, 1)
    results["subsid_insur"] = {
        "coverage": root, "target_cost": target,
        "points": [{"coverage": s, **r} for s, r in sorted(runs.items())]}
    print(f"Subsidised insurance costs as much as public protection at a "
          f"coverage share of {root:.4f}")
    save()

# %% Partly effective information campaign: perceived share k with cost
# efficiency 1 (RM1, risk_internaliz = k, full campaign cost)

if "rm" in CONDITIONS:
    runs = {}

    def f_rm(k):
        r = solve(risk_internaliz=k, information_campaign=True)
        r["efficiency"] = (D_BENCH - r["damages"]) / r["cost"]
        runs[k] = r
        print(f"  RM, perceived share {k:.4f}: cost {r['cost'] / 1e6:.2f} M, "
              f"cut {(D_BENCH - r['damages']) / 1e6:.2f} M, efficiency "
              f"{r['efficiency']:.3f} [{time.time() - T0:.0f} s]")
        return r["efficiency"] - 1

    k_bench = p["risk_internaliz"]
    cost = p["information_cost"] * (inputs["target"].sum()
                                    + inputs["households_RDP"].sum())
    cut_full = D_BENCH - saved_damages("no_misperception")
    k0 = k_bench + (1 - k_bench) * cost / cut_full
    root, _ = secant(f_rm, k0, k0 + 0.03, 5e-3, k_bench + 1e-3, 1)
    results["no_misperception"] = {
        "perceived_share": root, "benchmark_share": k_bench,
        "efficiency_full": cut_full / cost,
        "points": [{"perceived_share": k, **r}
                   for k, r in sorted(runs.items())]}
    print(f"A partly effective campaign breaks even when households perceive "
          f"{100 * root:.1f}% of flood risks (benchmark "
          f"{100 * k_bench:.0f}%)")
    save()

print(f"Saved {OUT} [{time.time() - T0:.0f} s]")
