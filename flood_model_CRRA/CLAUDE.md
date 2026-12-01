# flood_model_CRRA

Risk-averse version of `../flood_model`: households maximise CRRA expected
utility over the 11 flood states instead of valuing damages at their
expected value. Split from `flood_model` on 2026-10-01 (previously its RA
option).

It is an extension, not a copy: inputs (`data`), damages (`floods`),
parameters (`config`), the utility iteration (`solver.solve`) and the
risk-neutral parts of the markets come from `../flood_model`, which
`crra.py` puts on `sys.path`. Changes there (bug fixes, new inputs) apply
here too. See `../flood_model/CLAUDE.md` for the shared model, options and
outputs, and `crra.py`'s docstring for the CRRA model.

## Running

```
conda run -n nedum-2025 python flood_model_CRRA/run_crra.py               # default options
conda run -n nedum-2025 python flood_model_CRRA/run_crra.py --sp 1 --sandbag_course_cost 25 --CRRA 2
conda run -n nedum-2025 python flood_model_CRRA/tools/check_degenerate.py   # RA = RN without risk
```
Interactive use: `main.py` (`# %%` cells; from `python/` or
`flood_model_CRRA/`). From Python: `run_crra.run_model(options, param)`
returns `(outputs, converged, param, damages)`, as `flood_model`.

Outputs: same files and names as `flood_model`
(`simul_AF?_CC?_CO?_RM?_SP?_PS?` + tag), in `../../Output/flood_model_CRRA/`.
The names do not encode the CRRA coefficient: use `tag` (e.g. `_CRRA2`).
Runs take about 40-80 s (vs 2 s for `flood_model`).

## Layout

- `crra.py`: `PARAM` (CRRA coefficient θ, default 0.2772), `OUTPUT`, CRRA utility helpers, and `CRRAMarkets(solver.Markets)`, which overrides `formal_price`, `backyard_rent`, `informal_rent` and `backyard_supply`.
- `run_crra.py`: `run_model` (calls `run.run_model` with `CRRAMarkets`, so insurance reference runs are risk averse too) and CLI (flood_model's parser plus `--CRRA`).
- Insurance (SI1, redefined on 2026-10-08, see `../flood_model/CLAUDE.md`): insured groups' state damages are scaled by 1 - s (`Markets.perceived_factor`; the insurance pays a share s in every state), and the FP certainty-equivalent price is computed per group, c*_i = 1 / CE[1 / (1 + γ (1 - s_i) D̄_s)]. Damage accounting and ex-post utilities use certainty-equivalent consumption. SI1 at RM0: s = 0.8465 as in flood_model (2026-10-08).
- RDP owners' utility floor (flood_model, 2026-10-08; implemented here on 2026-11-27, user: "all the model updates from the risk-neutral case are also implemented in the risk-averse case"): `crra.PARAM` keeps `rdp_utility_floor` False by default (policy runs use RC1, which requires it off). With it on, `solver.Markets.rdp_transfer`'s bisection uses `CRRAMarkets.rdp_utility` (CE utility at the optimal share with transfer T, `_subset` with states), `backyard_supply(R, transfer)` and `rdp_budget(..., transfer)` include T, and `ex_post` adds the ex-post top-up (`_rdp_topup`: certain T_post lifting the CE to u_1, capped at the CE without own house/contents damages).
- Limited liability (2026-11-27): `ce_consumption` floors state consumption at zero (as flood_model's ex-post floor) instead of the odd extension; `_ce_bids` ignores floored states in its slope, `_share_search` uses max(z, 0). θ = 0.2772 kept (user decision, consumption RRA 1 - α(1 - θ) ≈ 0.46): a test benchmark gave a settlers' risk premium of ~1e-6 and results within 0.01% of risk neutral, while 7,155 RDP owners had negative perceived consumption in some state under the odd extension.
- RDP choice (flood_model option `rdp_choice`, RC; implemented here on 2026-11-27): `CRRAMarkets.set_rdp_occupancy` accepts a unit iff CE[z_s(μ = 0)]^α (q_FS - q0)^β A(x) >= u_1, perceived state damages net of insurance, contents included (`rdp_budget`).
- Accounting (2026-11-27): `accounting.household_damages` / `ex_post` dispatch to `CRRAMarkets.household_damages` / `ex_post` (`hasattr`), which use state consumption (`state_consumption`): contents damages γ Σ π_s D̄_s z_s at actual state consumption; ex-post utilities = certainty equivalents with actual state damages at the equilibrium choices (state z floored at 0); `ex_post_price` / `ex_post_price_ante` = certain income per unit of CE good (`marginal_price`, exact for FP/IB, first order for IS/RDP), used by output.py's EVs. Before, they used risk-neutral formulas with the CE z.
- Policy-scenario runs: `POLICY_VARIANT=risk_aversion[_land_tax]` in `../flood_model/main.py` (CRRAMarkets, `crra.PARAM`), outputs in `Output/policy_scenarios/risk_aversion[/land_tax]`. About 7-12 min per scenario; the 17 scenarios were run in 3 processes (`SCENARIO_ONLY=<labels>` each, then `SCENARIO_ONLY=none` to merge `summaries/*.json` into scenarios.json): 90 and 69 min. Results (2026-11-27, vs risk neutral, lump-sum funding): utilities within 0.01%; household damages 181 vs 186 M (contents valued at state consumption); same convergence pattern (best iterate 0.3-0.7% off, as RN); aggregate ex-post EV (all) Public P. +342.6 (RN +341.6), Subs. ins. +12.3 (+5.2), No RM -150.0 (-150.0) M ZAR. output.py reports θ with the consumption RRA 1 - α(1 - θ) = 0.46 (α = 0.747).
- `main.py`: cell script for the Interactive Window. Its setup cell reloads the flood_model modules from `../flood_model` and `crra`, `run_crra` from here (in that order).
- `tools/check_degenerate.py`: with every state damage set to the expected damage, compares `CRRAMarkets` to `solver.Markets` at fixed utilities and in equilibrium.

## Model

- Households maximise E[V(U_s)] with V(U) = U^(1-θ)/(1-θ) and U_s = A z_s^α (q - q0)^β over the 11 flood states. Utility levels are certainty equivalents, and equilibrium rents are the risk-averse bids.
  - Formal housing and backyard tenants have closed forms: 1 + γ E[D] becomes (E[(1 + γ D_s)^-a])^(-1/a), with a = α (1 - θ).
  - Settlements, where structure damage is additive, solve CE[z_s(R)] = z by safeguarded Newton (`_ce_bids`), which also drives the protection choice.
  - RDP owners' backyard share maximises their expected utility: safeguarded Newton when consumption is positive in all states, grid plus golden-section search otherwise (odd extension of utility for negative consumption). Since 2026-11-27 their contents risk is included (state income and margin divided by c_s = 1 + γ D̄^content_s; z_s stays linear in μ); it drops out with degenerate states, as in flood_model.
  - Formal developers stay risk neutral. θ = 1 is not handled.
- The legacy RA (flood_script) doubled state damages, ignored CC in state probabilities, used CRRA only for the protection choice and kept risk-neutral rents: this formulation has no legacy equivalent.

## Verification

- 2026-10-01 split: outputs are bit-identical to the previous `flood_model` RA1 runs (SP1 sandbag 25; CC1 RM1 SP1 sandbag 100).
- `tools/check_degenerate.py` (2026-10-01, configs 10101 with CRRA 0.2772 and 11011 with CRRA 2): at fixed utilities, all markets agree to 1e-15, except backyard supply in cells where RDP owners' net income is negative (see Known issues). The equilibria differ by up to 1e-5 (utilities) because the solver paths split when they go through such a cell (cell 2001 at iteration 27 for 11011), and the best-iterate rule then picks another near-tied iterate. With `return_best = False`, final utilities differ by 5e-9.

- 2026-11-27: `check_degenerate.py` (now with `--rc` (default 1), `--floor` and `--pp`, same taxes in both markets, and a comparison of `accounting.grid_outputs`): 10103 RC1, 10113 RC1 PP1, 10113 RC0 floor and 10100 RC0 floor OK (markets, transfers, top-ups and ex-post utilities to 1e-15; only contents damages differ under RM, up to 7% in a cell, valued at actual instead of planned consumption).

## Known issues

- **RDP owners with negative net income** (see `../flood_model/CLAUDE.md`): their composite good is negative for any backyard share. Since 2026-11-27 (zero floor), U = 0 in those states; if every state is at zero, the objective is flat and the search returns μ = 0, whereas flood_model applies (10). These cells have no backyard households in equilibrium, and under RC1 their units are declined.
- With θ >= 1, any state at zero consumption gives V = -inf (CE = 0): a positive subsistence floor would be needed (not implemented; θ < 1 in use).

- Sandbag levels (2026-10-01, SP 0-3 with raised floors, see `../flood_model/CLAUDE.md`): `check_degenerate.py 10103` passes at the market level, including the chosen levels.

Effects on results (CRRA 0.2772 vs RN, AF1 CC0 CO1 RM0 SP1, sandbag 250, unless stated; computed before the split, with the former one-level barrier rule):
- Allocation: settlements -3.4%, backyards +3.4%, mean settlement rent +2.5%, utilities within 0.1%.
- Protection take-up is unchanged at every positive sandbag cost: 0 at 250, 2,467 settler households at 100, 3,498 at 50, 7,595 at 25 (same with CC1).
- At zero cost, take-up is lower (79,453 vs 84,351), because there are fewer settlers.
- Stronger risk aversion barely helps. With CRRA 2, take-up is unchanged (2,467 at a cost of 100, 7,595 at 25). With CRRA 5, it is unchanged at 100 and only rises to 8,581 (6.3% of settlers) at 25.
- Why: sandbags only stop shallow, frequent, low-loss floods, whereas risk aversion mostly penalises rare deep floods.

## Editing notes

- Per iteration, the slow parts are the settlement bids (Newton on CE, twice under SP) and the backyard share search for cells with possibly negative consumption.
- Keep the override points in sync with `flood_model/solver.py` (see its CLAUDE.md editing notes), and rerun `tools/check_degenerate.py` after changes on either side.
