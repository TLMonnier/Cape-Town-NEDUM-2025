"""Risk-averse households: CRRA expected utility over flood states.

Extends the risk-neutral model in ../flood_model, whose inputs, flood
damages and solver are reused (this module puts ../flood_model on sys.path).
CRRAMarkets only overrides how households bid for housing and how RDP owners
rent out their backyards. Equation numbers refer to ../flood_model/main.tex.

Flood states. floods.py splits each year into 11 flood states s, with
probability π_s and damage D̄_s(x) (fraction of capital destroyed); the
expected damage is ρ(x) = Σ_s π_s D̄_s(x). In flood_model, households value
damages at ρ, as if fully insured at an actuarially fair premium. Here they
are uninsured: the budget constraint (2) holds state by state, and the
composite good z_s they are left with varies across states. For instance,
for backyard tenants paying rent R,
    (1 + γ D̄^content_s(x)) z_s = ỹ_i(x) - q_I R.

Preferences. With state utility U_s = z_s^α (q - q0)^(1-α) A(x) B_h (1),
households maximise
    E[V(U_s)] = Σ_s π_s V(U_s),  V(U) = U^(1-θ) / (1-θ),
with relative risk aversion θ = param["CRRA"], and utility levels u are
certainty equivalents: u = V^(-1)(E[V(U_s)]). Since A, B_h and q do not vary
across states, a dwelling gives utility u iff the certainty-equivalent
composite good
    CE[z_s] = φ^(-1)(V^(-1)(E[V(φ(z_s))])),  φ(z) = z^α,
            = (Σ_s π_s z_s^(α(1-θ)))^(1 / (α(1-θ)))   (a power mean),
equals the certain composite good z yielding u (z_h(x, u) in solver.py).
Negative consumption (possible when structure damages are subtracted from
income) is valued with the odd extensions φ(z) = -(-z)^α and
V(x) = -(-x)^(1-θ) / (1-θ) if θ < 1, and with V = -inf if θ >= 1. θ = 1
(log utility) is not handled by the backyard supply below.

Household choices (developers stay risk neutral and keep using ρ):
- FP households: only contents are at risk, z_s = (ỹ - q R) / (1 + γ D̄_s),
  so CE[z_s] = (ỹ - q R) / c* with c* = 1 / CE[1 / (1 + γ D̄^content_s)].
  The risk-neutral formulas (5)-(6) apply with c* instead of 1 + γ ρ.
- IB tenants and IS settlers: the bid rent ψ solves CE[z_s(ψ)] = z_h(x, u),
  replacing (7)-(8), with z_s(R) = (net_s - q_I R) / (1 + γ D̄^content_s),
  net_s = ỹ for tenants and, for settlers,
  net_s = ỹ - (ρ + δ) v_I - D̄^struct_s v_I (- k c_SP with k sandbag
  levels under SP). Under SP, settlers choose the number of levels that
  maximises their risk-averse bid.
- RDP owners: the backyard share μ maximises E[V(U_s)] with
  U_s = φ(z_s) (q_FS - μ Y - q0)^(1-α) A(x), replacing (10), where
  z_s = [ỹ_1 - (ρ + D̄^struct_FS,s) v_FS + μ Y (R - Z_s)] / c_s,
  Z_s = (ρ + D̄^struct_IB,s + δ) v_I / q_I and c_s = 1 + γ D̄^content_FS,s
  (contents risk included since 2026-11-27; it drops out of μ in
  flood_model, and with degenerate states).
- RDP choice (RC1, since 2026-11-27): owners accept the unit iff
  CE[z_s(μ = 0)]^α (q_FS - q0)^(1-α) A(x) >= u_1 (set_rdp_occupancy).

Accounting (since 2026-11-27, accounting.household_damages and ex_post
call household_damages and ex_post here): households spend their income
net of rent and structure costs in every state; contents damages are
γ Σ_s π_s D̄^content_s z_s at the actual state consumption; ex-post
utilities are certainty equivalents with actual state damages at the
equilibrium choices (state consumption floored at zero); EVs use
marginal_price, the certain income per unit of CE composite good.

Check: with degenerate states (D̄_s = ρ in every state), this model must
reproduce flood_model (tools/check_degenerate.py).
"""
import sys
from pathlib import Path

import numpy as np

_FLOOD_MODEL = Path(__file__).resolve().parents[1] / "flood_model"
if str(_FLOOD_MODEL) not in sys.path:
    sys.path.insert(0, str(_FLOOD_MODEL))

import accounting  # noqa: E402  (flood_model)
import config  # noqa: E402
import solver  # noqa: E402

# Parameters added to config.PARAM
PARAM = {
    "CRRA": 0.2772,                # θ, relative risk aversion
    # RDP owners' utility floor (flood_model solver docstring; implemented
    # for risk-averse owners since 2026-11-27): off by default, as before
    # (and required off under RDP choice, RC1)
    "rdp_utility_floor": False,
}
OUTPUT = config.ROOT / "Output" / "flood_model_CRRA"


def odd_power(x, e):
    """sign(x) |x|^e: power function extended to negative x."""
    return np.sign(x) * np.abs(x) ** e


def crra(x, gamma):
    """CRRA utility V(x) = x^(1-gamma)/(1-gamma) (log x if gamma = 1). For
    x <= 0: -(-x)^(1-gamma)/(1-gamma) if gamma < 1, -inf otherwise."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if gamma < 1:
            return odd_power(x, 1 - gamma) / (1 - gamma)
        v = np.log(x) if gamma == 1 else x ** (1 - gamma) / (1 - gamma)
        return np.where(x > 0, v, -np.inf)


def crra_inverse(v, gamma):
    """Inverse of crra (-inf maps to 0 if gamma >= 1)."""
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        if gamma < 1:
            return odd_power(v * (1 - gamma), 1 / (1 - gamma))
        if gamma == 1:
            return np.exp(v)
        return (v * (1 - gamma)) ** (1 / (1 - gamma))


class CRRAMarkets(solver.Markets):
    """Housing markets with risk-averse households (see module docstring)."""

    def __init__(self, p, inputs, damages, options):
        super().__init__(p, inputs, damages, options)
        # State damages D̄_s as perceived by agents and borne net of
        # insurance (SI1 reimburses a share s in every state), (11, cells):
        # factors k or k (1 - s) as in solver.Markets.dmg
        sel = self.sel
        self.proba = damages["proba"]
        self.states = {n: self.perceived_factor(n) * v[:, sel]
                       for n, v in damages["states"].items()}
        # With `level` sandbag levels (states_protec[level], level >= 1)
        self.states_protec = {
            level: {n: self.perceived_factor(n) * v[:, sel]
                    for n, v in d.items()}
            for level, d in damages["states_protec"].items()}
        # FP households of group i: certainty-equivalent price of the
        # composite good, c*_i = 1 / CE[1 / (1 + γ (1 - s_i) D̄^content_s)],
        # instead of 1 + γ (1 - s_i) ρ^content, (groups, cells)
        f = p["fraction_z_dwellings"]
        self.formal_price = np.array([
            1 / self.ce_consumption(
                1 / (1 + f * (1 - s) * self.states["contents_formal"]))
            for s in self.coverage])

    # --- Expected CRRA utility over flood states ----------------------------

    def expected_utility(self, U):
        """E[V(U_s)], flood states on the first axis."""
        return np.tensordot(self.proba, crra(U, self.p["CRRA"]), 1)

    def ce_consumption(self, z):
        """CE[z_s]: certain composite good yielding the same expected CRRA
        utility as state-contingent z_s (states on the first axis).
        State-invariant utility factors (A, B_h, q) cancel out.

        Limited liability (2026-11-27, as the consumption floor of
        flood_model's ex-post utilities): state consumption is floored at
        zero, max(z_s, 0) (damages beyond the budget are not paid), instead
        of the former odd extension of utility to negative consumption. With
        θ < 1, V(0) = 0; with θ >= 1, V(0) = -inf, so any state at zero
        gives CE = 0."""
        alpha = self.p["alpha"]
        U = crra_inverse(self.expected_utility(
            np.maximum(z, 0) ** alpha), self.p["CRRA"])
        return odd_power(U, 1 / alpha)

    # --- Bid rents ----------------------------------------------------------

    def backyard_rent(self, z):
        return self.crra_bids("backyard", z)

    def informal_rent(self, z, level):
        return self.crra_bids("informal", z, level)

    def crra_bids(self, market, z_target, level=0):
        """Risk-averse bid rents (groups, cells), solving
        CE[z_s(R)] = z_target.

        In flood state s, the composite good is
        z_s(R) = (net_s - q R) / (1 + γ D̄^content_s), with net_s = ỹ for
        backyard tenants, and net_s = ỹ - k c_SP - (ρ + δ) v_I
        - D̄^struct_s v_I in settlements with k = `level` sandbag levels
        (state damages net of protection). Only groups with access and a
        positive highest state-contingent bid can bid a positive rent.
        """
        p = self.p
        states = self.states_protec[level] if level else self.states
        g, c = np.nonzero(np.repeat(~self.no_access[market][:, None],
                                    len(self.cells), 1))
        price = (1 + p["fraction_z_dwellings"]
                 * states[f"contents_{market}"][:, c])
        net = np.broadcast_to(self.y[g, c], price.shape)
        if market == "informal":
            s = p["informal_structure_value"]
            net = ((self.y[g, c]
                    - level * self.sandbag_price
                    - s * (p["interest_rate"] + p["depreciation_rate"]))[None]
                   - (states["structure_informal_settlements"][:, c] * s))
        zt = z_target[g, c]
        keep = np.max(net - price * zt[None], 0) > 0
        R = np.zeros(z_target.shape)
        R[g[keep], c[keep]] = self._ce_bids(
            net[:, keep], price[:, keep], zt[keep], p["shack_size"])
        return solver._clean(R)

    def _ce_bids(self, net, price, z_target, q, n_iter=30, tol=1e-9):
        """Solve CE[(net_s - q R) / price_s] = z_target for R (states x
        pairs) by Newton's method, safeguarded by bisection.

        CE decreases with R, so the solution lies between the lowest and
        highest state-contingent bids (net_s - price_s z_target) / q. Newton
        starts from the highest; it is exact in one step when net_s is
        state-invariant (CE is then linear in R), and converges monotonically
        otherwise when CE is concave (e.g. power means of order <= 1 for
        positive consumption).
        """
        R_state = (net - price * z_target[None]) / q
        low, high = R_state.min(0), R_state.max(0)
        R = high.copy()
        # d CE / d R = E[ψ'(z_s) dz_s/dR] / ψ'(CE), ψ = V o φ,
        # ψ'(z) proportional to |z|^(α (1 - θ) - 1)
        e = self.p["alpha"] * (1 - self.p["CRRA"]) - 1
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            for _ in range(n_iter):
                z = (net - q * R[None]) / price
                ce = self.ce_consumption(z)
                gap = ce - z_target
                low = np.where(gap > 0, R, low)
                high = np.where(gap <= 0, R, high)
                # States at the zero floor (limited liability) do not move
                slope = (-q * np.tensordot(
                    self.proba, np.where(z > 0, np.abs(z) ** e / price, 0), 1)
                    / np.abs(ce) ** e)
                new = R - gap / slope
                new = np.where(np.isfinite(new) & (new >= low) & (new <= high),
                               new, (low + high) / 2)
                done = np.abs(new - R) <= tol * np.maximum(1, np.abs(R))
                R = new
                if done.all():
                    break
        return R

    # --- Backyard supply by RDP owners --------------------------------------

    def backyard_supply(self, R, transfer=0):
        # transfer: RDP utility floor (rdp_transfer; 0 without it)
        return 1000000 * self._crra_backyard_share(R, transfer)

    def _crra_backyard_share(self, R, transfer=0):
        """Backyard share μ maximising the owners' expected CRRA utility.

        State s: U_s = φ(z_s) (H - Y μ)^β, with H = q_FS - q0 and composite
        good z_s = income_s + Y μ margin_s (rdp_budget, with the floor's
        transfer T in income). Only cells with a positive rent matter.
        """
        p = self.p
        B = p["backyard_size"]
        income, margin = self.rdp_budget(R, self.states, transfer)
        # z_s is linear in μ: positive on [0, 1] iff positive at both ends
        regular = ((np.min(income, 0) > 0)
                   & (np.min(income + B * margin, 0) > 0))
        share = np.zeros(len(R))
        for cells, solve in [(regular & (R > 0), self._share_newton),
                             (~regular & (R > 0), self._share_search)]:
            if cells.any():
                share[cells] = solve(income[:, cells], margin[:, cells])
        return share

    def rdp_budget(self, R, states, transfer=0):
        """RDP owners' composite good in state s, z_s = income_s
        + Y μ margin_s, as (income_s, margin_s), each (11, cells):
            income_s = (ỹ_1 - (ρ + D̄^struct_FS,s) v_FS + T) / c_s,
            margin_s = (R - Z_s) / c_s,  c_s = 1 + γ D̄^content_FS,s,
        with Z_s = (ρ + D̄^struct_IB,s + δ) v_I / q_I and the state damages
        `states` (perceived: self.states) and T the utility floor's certain
        lump-sum transfer (0 without it). Contents risk is included (it
        drops out of the choice of μ in flood_model, not under risk
        aversion; with degenerate states, μ is the same as there)."""
        p = self.p
        V = p["subsidized_structure_value"]
        price = 1 + p["fraction_z_dwellings"] * states["contents_subsidized"]
        income = (self.y[0] - p["depreciation_rate"] * V
                  - states["structure_subsidized_1"] * V + transfer)
        margin = R - ((p["depreciation_rate"] + states["structure_backyards"]
                       + p["interest_rate"])
                      * (p["informal_structure_value"] / p["shack_size"]))
        return income / price, margin / price

    # --- RDP choice (RC1) ---------------------------------------------------

    def set_rdp_occupancy(self, u_1):
        """As solver.Markets.set_rdp_occupancy, with risk-averse owners:
        they accept the unit in cell x iff its certainty-equivalent utility
        without renting out the backyard, CE[z_s]^α (q_FS - q0)^(1-α) A(x),
        is at least u_1, with z_s = income_s (rdp_budget, perceived state
        damages net of insurance). They decline where CE[z_s] <= 0."""
        self.rdp_cells = self.rdp_offered > 0
        if self.options.get("rdp_choice"):
            p = self.p
            income, _ = self.rdp_budget(np.zeros(len(self.cells)),
                                        self.states)
            z = np.nan_to_num(self.ce_consumption(income))
            U = (np.maximum(z, 0) ** p["alpha"]
                 * (p["RDP_size"] + p["backyard_size"] - p["q0"])
                 ** p["beta"] * self.amenities)
            self.rdp_cells = self.rdp_cells & (U >= u_1)
        self.rdp_vacant = np.where(self.rdp_cells, 0, self.rdp_offered)

    # --- RDP owners' utility floor (solver.Markets.rdp_transfer) ------------

    def rdp_utility(self, R, transfer):
        """Certainty-equivalent utility of RDP owners at their optimal
        backyard share (_crra_backyard_share) for backyard rent R and the
        floor's lump-sum transfer T, CE[z_s]^α (q_FS - μ Y - q0)^(1-α) A(x),
        and their CE composite good (used by rdp_borne for the bound
        T <= own expected damages). Replaces solver.Markets.rdp_utility in
        rdp_transfer, whose bisection is unchanged."""
        p = self.p
        share = self._crra_backyard_share(R, transfer)
        income, margin = self.rdp_budget(R, self.states, transfer)
        z = np.nan_to_num(self.ce_consumption(
            income + p["backyard_size"] * share * margin))
        U = (np.maximum(z, 0) ** p["alpha"]
             * (p["RDP_size"] + p["backyard_size"] * (1 - share)
                - p["q0"]) ** p["beta"] * self.amenities)
        return U, z

    def _subset(self, cells):
        """solver.Markets._subset, with the state damages."""
        sub = super()._subset(cells)
        sub.states = {n: v[:, cells] for n, v in self.states.items()}
        return sub

    # --- Damage accounting and ex-post welfare over flood states ------------

    def marginal_price(self, z, c):
        """Certain income per unit of certainty-equivalent composite good,
        1 / (d CE[z_s] / d X), for z_s = (X - D_s) / c_s (states first;
        states at the consumption floor z_s = 0 do not count):
            d CE / d X = E[z_s^(a-1) / c_s] / CE^(a-1),  a = α (1 - θ).
        With a single state, it is c (the risk-neutral price 1 + γ ρ).
        Used for equivalent variations (first order in the income change);
        the expected price E[c_s] where CE <= 0."""
        e = self.p["alpha"] * (1 - self.p["CRRA"]) - 1
        c = np.broadcast_to(c, z.shape)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            ce = self.ce_consumption(z)
            w = np.where(z > 0, np.abs(z) ** e / c, 0)
            price = np.abs(ce) ** e / np.tensordot(self.proba, w, 1)
        fallback = np.tensordot(self.proba, c, 1)
        return np.where(np.isfinite(price) & (ce > 0), price, fallback)

    def _states_by_level(self, states, level, protec):
        """Settlement state damages at the sandbag level of each cell."""
        out = {}
        for n in ("contents_informal", "structure_informal_settlements"):
            v = states[n].copy()
            for k, dk in protec.items():
                v = np.where(level[None] == k, dk[n], v)
            out[n] = v
        return out

    def state_consumption(self, outputs):
        """Composite good by flood state, for each housing type h, as
        (z_eq, z_ante, z_actual, c_ante, c_actual, contents rate):
            z_eq: (groups, cells) equilibrium certainty-equivalent good
                (from the utility levels; RDP owners: CE of z_ante);
            z_ante, z_actual: (11, groups, cells) state consumption with
                perceived and actual damages borne (net of insurance), at
                the equilibrium location, dwelling, rent, sandbag level and
                backyard share (actual: floored at zero, as in flood_model);
            c_ante, c_actual: state prices 1 + γ D̄^content_s borne;
            contents rate: (11, cells) gross actual contents damage D̄_s.
        Households spend their income net of rent (and of the costs of
        their structures) in every state: with z_s = (X - D^struct_s) /
        c_s, X is recovered from the equilibrium CE z (FP, IB: X = c* z
        with c* = 1 / CE[1 / c_s]) or from the rent (IS, RDP)."""
        p, sel = self.p, self.sel
        alpha, beta, q0 = p["alpha"], p["beta"], p["q0"]
        gamma, v_I = p["fraction_z_dwellings"], p["informal_structure_value"]
        u = outputs["utility"]
        s = self.coverage[0]
        actual = {n: v[:, sel] for n, v in self.damages["states"].items()}
        borne = {n: (1 if n in solver.FORMAL_SERIES else 1 - s) * v
                 for n, v in actual.items()}
        out = []
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            # FP: contents only, price by group (insurance)
            Q = outputs["dwelling_size"][0][sel]
            z = (u[:, None] / (self.amenities * (Q - q0) ** beta)) \
                ** (1 / alpha)
            unins = (1 - self.coverage)[None, :, None]
            c_p = 1 + gamma * unins * self.states["contents_formal"][:, None]
            c_a = 1 + gamma * unins * actual["contents_formal"][:, None]
            X = z * self.formal_price
            out.append((z, X / c_p, X / c_a, c_p, c_a,
                        actual["contents_formal"]))
            # IB tenants: contents only
            z = self._composite_good(u, p["pocket_backyard"])
            c_p = 1 + gamma * self.states["contents_backyard"]
            c_a = 1 + gamma * borne["contents_backyard"]
            X = z / self.ce_consumption(1 / c_p)
            out.append((z, X / c_p[:, None], X / c_a[:, None],
                        c_p[:, None], c_a[:, None],
                        actual["contents_backyard"]))
            # IS settlers: income net of rent, sandbags and shack costs
            level = np.nan_to_num(outputs["mask_self_protec"][sel]).astype(int)
            per = self._states_by_level(self.states, level, self.states_protec)
            act_protec = {k: {n: v[:, sel] for n, v in d.items()}
                          for k, d in self.damages["states_protec"].items()}
            gross = self._states_by_level(actual, level, act_protec)
            R = np.nan_to_num(outputs["rent"][2][sel])
            Y = (self.y - level * self.sandbag_price
                 - v_I * (p["interest_rate"] + p["depreciation_rate"])
                 - p["shack_size"] * R)
            z = self._composite_good(u, p["pocket_informal"])
            c_p = 1 + gamma * per["contents_informal"]
            c_a = 1 + gamma * (1 - s) * gross["contents_informal"]
            z_p = (Y[None] - (per["structure_informal_settlements"]
                              * v_I)[:, None]) / c_p[:, None]
            z_a = np.maximum(Y[None] - ((1 - s) * v_I * gross[
                "structure_informal_settlements"])[:, None], 0) / c_a[:, None]
            out.append((z, z_p, z_a, c_p[:, None], c_a[:, None],
                        gross["contents_informal"]))
            # RDP owners (group 1) at their backyard share and rent
            mu = outputs["housing_supply"][1][sel] / 1000000
            R = np.nan_to_num(outputs["rent"][1][sel])
            T = outputs["rdp_transfer"][0][sel]      # utility floor
            B = p["backyard_size"]
            inc, mar = self.rdp_budget(R, self.states, T)
            z_p = inc + B * mu * mar
            inc, mar = self.rdp_budget(R, borne, T)
            z_a = np.maximum(inc + B * mu * mar, 0)
            c_p = 1 + gamma * self.states["contents_subsidized"]
            c_a = 1 + gamma * borne["contents_subsidized"]
            z = np.maximum(np.nan_to_num(self.ce_consumption(z_p)), 0)
            # Group 1 only (zeros for the other groups)
            Z, Zp, Za = (np.zeros((4, len(z))),
                         np.zeros((len(z_p), 4, len(z))),
                         np.zeros((len(z_p), 4, len(z))))
            Z[0], Zp[:, 0], Za[:, 0] = z, z_p, z_a
            out.append((Z, Zp, Za, c_p[:, None], c_a[:, None],
                        actual["contents_subsidized"]))
        return out

    def household_damages(self, outputs):
        """accounting.household_damages with contents damages over flood
        states: γ Σ_s π_s D̄^content_s z_s, with z_s the actual state
        consumption (state_consumption); structures as in flood_model
        (expected damages times structure values, linear in the states)."""
        acc = accounting.household_damages_rn(self, outputs)
        gamma = self.p["fraction_z_dwellings"]
        hh = acc["households"]
        contents = np.zeros_like(hh)
        for h, (_, _, z_a, _, _, rate) in enumerate(self.state_consumption(
                outputs)):
            value = np.tensordot(self.proba, rate[:, None] * z_a, 1)
            contents[h] = np.nan_to_num(hh[h] * gamma * value)
        own = contents.copy()
        own[1:] += acc["structure"][1:]
        return {**acc, "contents": contents, "own": own,
                "reimbursed": self.coverage[None, :, None] * own}

    def informal_level_damages(self, outputs):
        """Settlers' total actual damages with k = 0, ..., 3 sandbag levels,
        (4, cells) (NaN above SP), at their equilibrium locations and actual
        state consumption (accounting.grid_outputs; flood_model uses the
        equilibrium z): contents γ Σ_s π_s D̄^k_s z_s, shacks ρ^k v_I."""
        p, sel = self.p, self.sel
        gamma, v_I = p["fraction_z_dwellings"], p["informal_structure_value"]
        hh = outputs["households"][2][:, sel]
        z_a = self.state_consumption(outputs)[2][2]       # (11, groups, cells)
        rates = {0: {n: self.damages["states"][n][:, sel] for n in (
            "contents_informal", "structure_informal_settlements")}}
        rates.update({k: {n: v[:, sel] for n, v in d.items()}
                      for k, d in self.damages["states_protec"].items()})
        out = np.full((4, len(self.cells)), np.nan)
        for k, d in rates.items():
            contents = np.tensordot(self.proba, d["contents_informal"][:, None]
                                    * z_a, 1)
            shack = self.damages["expected" if k == 0 else
                                 "expected_protec"]
            shack = (shack if k == 0 else shack[k])[
                "structure_informal_settlements"][sel]
            out[k] = np.nansum(hh * (gamma * contents + shack * v_I), 0)
        return out

    def ex_post(self, outputs):
        """accounting.ex_post for risk-averse households: utilities are
        certainty equivalents over flood states. Ex ante (equilibrium):
        perceived damages; ex post: actual damages borne (net of insurance)
        at the equilibrium location, dwelling, rent, sandbag level and
        backyard share, with state consumption floored at zero:
            z_post = CE[z_s actual],  u_post = u (z_post / z)^α
        (RDP owners: u = z^α (q_FS - μ Y - q0)^(1-α), without A(x)).
        price and price_ante: certain income per unit of CE good
        (marginal_price), with actual and perceived damages.

        RDP owners' utility floor (p["rdp_utility_floor"], as in
        accounting.ex_post): where their ex-post CE utility
        z_post^α (q_FS - μ Y - q0)^(1-α) A(x) is below u_1, a certain
        top-up T_post lifts z_post to z_floor = (u_1 / ((q_FS - μ Y -
        q0)^(1-α) A(x)))^(1/α), or to the CE with no own damages to the
        house and contents if that is lower (transfers never exceed their
        own damages), found by bisection (rdp_topup)."""
        p, sel = self.p, self.sel
        alpha, beta = p["alpha"], p["beta"]
        hh = outputs["households"][:, :, sel]
        shape = hh.shape
        z, z_post, u, u_post, price, price_ante = (np.zeros(shape)
                                                   for _ in range(6))
        u_eq = outputs["utility"]
        topup = np.zeros(len(self.cells))
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            consumption = self.state_consumption(outputs)
            for h, (z_eq, z_p, z_a, c_p, c_a, _) in enumerate(consumption):
                zp = np.maximum(np.nan_to_num(self.ce_consumption(z_a)), 0)
                z[h], z_post[h] = z_eq, zp
                price[h] = self.marginal_price(z_a, c_a)
                price_ante[h] = self.marginal_price(z_p, c_p)
                if h < 3:
                    u[h] = np.broadcast_to(u_eq[:, None], shape[1:])
                    u_post[h] = u[h] * (zp / z_eq) ** alpha
            mu = outputs["housing_supply"][1][sel] / 1000000
            housing = (p["RDP_size"] + p["backyard_size"] * (1 - mu)
                       - p["q0"]) ** beta
            if p["rdp_utility_floor"]:
                topup, z_post[3, 0], z_a = self._rdp_topup(
                    outputs, housing, z_post[3, 0], u_eq[0])
                price[3, 0] = self.marginal_price(
                    z_a, consumption[3][4][:, 0])
            u[3, 0] = z[3, 0] ** alpha * housing
            u_post[3, 0] = z_post[3, 0] ** alpha * housing
            z[3, 1:] = z_post[3, 1:] = u[3, 1:] = u_post[3, 1:] = 0
        return {"households": hh, "z": np.nan_to_num(z),
                "z_post": np.nan_to_num(z_post), "u": np.nan_to_num(u),
                "u_post": np.nan_to_num(u_post), "price": price,
                "price_ante": price_ante, "rdp_topup": topup}

    def _rdp_topup(self, outputs, housing, z_post, u_1):
        """Ex-post top-up of the RDP owners' utility floor (ex_post): returns
        (T_post, z_post with it, actual state consumption with it)."""
        p, sel = self.p, self.sel
        s = self.coverage[0]
        borne = {n: (1 - s) * v[:, sel]
                 for n, v in self.damages["states"].items()}
        mu = outputs["housing_supply"][1][sel] / 1000000
        R = np.nan_to_num(outputs["rent"][1][sel])
        T_eq = outputs["rdp_transfer"][0][sel]
        B = p["backyard_size"]

        def state_z(T, damages=borne, floor=True):
            inc, mar = self.rdp_budget(R, damages, T_eq + T)
            z = inc + B * mu * mar
            return np.maximum(z, 0) if floor else z

        z_floor = (u_1 / (self.amenities * housing)) ** (1 / p["alpha"])
        # No own damages to the house and contents (shacks still borne)
        no_own = {**borne, "structure_subsidized_1": 0 * borne[
            "structure_subsidized_1"], "contents_subsidized": 0 * borne[
            "contents_subsidized"]}
        cap = np.nan_to_num(self.ce_consumption(state_z(0, no_own)))
        target = np.minimum(z_floor, cap)
        low_cells = self.rdp_cells & (z_post < target * (1 - 1e-10))
        T = np.zeros(len(R))
        if low_cells.any():
            lo = np.zeros(low_cells.sum())
            # Enough for every state to reach the target
            c = 1 + p["fraction_z_dwellings"] * borne["contents_subsidized"]
            hi = np.max(c[:, low_cells] * (target[low_cells] - state_z(
                0, floor=False)[:, low_cells]), 0) + 1
            for _ in range(60):
                mid = (lo + hi) / 2
                T[low_cells] = mid
                ce = np.nan_to_num(self.ce_consumption(state_z(T)))
                short = ce[low_cells] < target[low_cells]
                lo, hi = np.where(short, mid, lo), np.where(short, hi, mid)
                if np.max(hi - lo) < 1e-6:
                    break
            T[low_cells] = hi
        z_a = state_z(T)
        z_post = np.where(low_cells, np.nan_to_num(self.ce_consumption(z_a)),
                          z_post)
        return T, z_post, z_a

    def _share_newton(self, income, margin, n_iter=30, tol=1e-12):
        """Optimal share when consumption is positive in all states.

        The log of the certainty-equivalent utility,
        β log(H - Y μ) + α log CE[z_s(μ)], is concave in μ (power means of
        order <= 1 of linear functions are concave), so its slope
        g = -β Y / h + α Y S1 / S0, with S_k = E[z_s^(a-k) margin_s^k] and
        a = α (1 - θ), decreases: safeguarded Newton on [0, 1].
        """
        p = self.p
        alpha, beta, B = p["alpha"], p["beta"], p["backyard_size"]
        H = p["RDP_size"] + B - p["q0"]
        a = alpha * (1 - p["CRRA"])

        def slope(m, inc, mar):
            z = inc + B * m * mar
            z2 = z ** (a - 2)
            S0, S1, S2 = (np.tensordot(self.proba, v, 1)
                          for v in (z2 * z * z, z2 * z * mar, z2 * mar * mar))
            h = H - B * m
            return (-beta * B / h + alpha * B * S1 / S0,
                    -beta * B ** 2 / h ** 2
                    + alpha * B ** 2 * ((a - 1) * S2 * S0 - a * S1 ** 2)
                    / S0 ** 2)

        n = income.shape[1]
        share = np.where(slope(np.zeros(n), income, margin)[0] <= 0, 0.,
                         np.where(slope(np.ones(n), income, margin)[0] >= 0,
                                  1., np.nan))
        inner = np.isnan(share)
        inc, mar = income[:, inner], margin[:, inner]
        low, high = np.zeros(inner.sum()), np.ones(inner.sum())
        m = np.full(inner.sum(), 0.5)
        for _ in range(n_iter):
            g, dg = slope(m, inc, mar)
            low, high = np.where(g > 0, m, low), np.where(g > 0, high, m)
            new = m - g / dg
            new = np.where(np.isfinite(new) & (new >= low) & (new <= high),
                           new, (low + high) / 2)
            done = np.abs(new - m) <= tol
            m = new
            if done.all():
                break
        share[inner] = m
        return share

    def _share_search(self, income, margin, n_grid=100, n_iter=30):
        """Optimal share when consumption can be negative in some state.

        With limited liability (state consumption floored at zero, see
        ce_consumption; the odd extension of utility before 2026-11-27),
        E[V(U_s)] has a kink wherever some z_s reaches zero and can have
        several local maxima. It is evaluated on a grid over [0, 1] that
        includes these points, so that the objective is smooth between
        consecutive points, then refined by golden-section search on the
        intervals on both sides of the best point (precision ~1e-8)."""
        p = self.p
        B = p["backyard_size"]
        H = p["RDP_size"] + B - p["q0"]

        def objective(m):
            """E[V(U_s)] for shares m (cells, or points x cells)."""
            m = m[..., None, :] if m.ndim == 2 else m
            U = (np.maximum(income + B * m * margin, 0) ** p["alpha"]
                 * (H - B * m) ** p["beta"])
            v = np.tensordot(crra(U, p["CRRA"]), self.proba, (-2, 0))
            return np.where(np.isnan(v), -np.inf, v)

        n = income.shape[1]
        cols = np.arange(n)
        with np.errstate(divide="ignore", invalid="ignore"):
            cusps = -income / (B * margin)
        points = np.sort(np.concatenate([
            np.repeat(np.linspace(0, 1, n_grid + 1)[:, None], n, 1),
            np.where((cusps > 0) & (cusps < 1), cusps, np.nan)]), 0)
        values = objective(points)
        best = np.argmax(values, 0)
        share, value = points[best, cols], values[best, cols]
        anchor = share
        ratio = (np.sqrt(5) - 1) / 2
        for side in (-1, 1):
            other = points[np.clip(best + side, 0, len(points) - 1), cols]
            other = np.where(np.isnan(other), anchor, other)
            low, high = np.minimum(anchor, other), np.maximum(anchor, other)
            for _ in range(n_iter):
                left = high - ratio * (high - low)
                right = low + ratio * (high - low)
                go_left = objective(left) >= objective(right)
                low = np.where(go_left, low, left)
                high = np.where(go_left, right, high)
            candidate = (low + high) / 2
            better = objective(candidate) > value
            share = np.where(better, candidate, share)
            value = np.where(better, objective(candidate), value)
        return share
