# ========================================================================================
#  (C) (or copyright) 2026. Triad National Security, LLC. All rights reserved.
#
#  This program was produced under U.S. Government contract 89233218CNA000001 for Los
#  Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
#  for the U.S. Department of Energy/National Nuclear Security Administration. All rights
#  in the program are reserved by Triad National Security, LLC, and the U.S. Department
#  of Energy/National Nuclear Security Administration. The Government is granted for
#  itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
#  license in this material to reproduce, prepare derivative works, distribute copies to
#  the public, perform publicly and display publicly, and to permit others to do so.
# ========================================================================================
# This file was made in part with generative AI.

# Regression test: pressure and temperature relaxation of a uniform, periodic mixture
# for every closure mode, against the continuous relaxation equations
#   d alpha_k/dt = alpha_k (p_k - pi) / (K_k tau_p),  pi = sum(alpha p/K) / sum(alpha/K)
#   dE_k/dt = -pi d alpha_k/dt + C_k (Tbar - T_k) / tau_T
# and their equilibrium limits.

import logging
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq, root

logger = logging.getLogger("riot" + __name__[7:])

file_id = "closure/closure"


#
# Reference solutions
#
def parse_input(text):
    blocks, block = {}, None
    for line in text.splitlines():
        line = line.split("#")[0].strip()
        if line.startswith("<"):
            block = line.strip("<>")
            blocks[block] = {}
        elif "=" in line and block is not None:
            k, v = line.split("=", 1)
            blocks[block][k.strip()] = v.strip()
    return blocks


def make_eos(blk):
    import singularity_eos as s

    f = lambda k: float(blk[k])
    if blk["eos_type"] == "IdealGas":
        return s.IdealGas(f("Gamma") - 1.0, f("Cv"))
    if blk["eos_type"] == "Gruneisen":
        keys = ["C0", "s1", "s2", "s3", "G0", "b", "rho0", "T0", "P0", "Cv"]
        return s.Gruneisen(*[f(k) for k in keys])
    raise ValueError(blk["eos_type"])


class Mixture:
    def __init__(self, eos, m, alpha, E):
        self.eos, self.m = eos, np.asarray(m)
        self.alpha0, self.E0 = np.asarray(alpha), np.asarray(E)
        self.n = len(eos)

    def props(self, alpha, E):
        rho = self.m / alpha
        e = E / self.m
        out = {k: np.empty(self.n) for k in ("p", "K", "G", "T", "cv")}
        for k, eos in enumerate(self.eos):
            out["p"][k] = eos.PressureFromDensityInternalEnergy(rho[k], e[k])
            out["K"][k] = eos.BulkModulusFromDensityInternalEnergy(rho[k], e[k])
            out["G"][k] = eos.GruneisenParamFromDensityInternalEnergy(rho[k], e[k])
            out["T"][k] = eos.TemperatureFromDensityInternalEnergy(rho[k], e[k])
            out["cv"][k] = eos.SpecificHeatFromDensityInternalEnergy(rho[k], e[k])
        return out

    def energy(self, alpha, T):
        return np.array(
            [
                m * eos.InternalEnergyFromDensityTemperature(m / a, T)
                for eos, m, a in zip(self.eos, self.m, alpha)
            ]
        )

    def common_temperature(self, alpha, Etot, T):
        f = lambda t: self.energy(alpha, t).sum() / Etot - 1.0
        lo, hi = 0.5 * T.min(), 2.0 * T.max()
        return brentq(f, lo, hi, xtol=1e-14 * hi, rtol=1e-15)

    def pressure_equilibrium(self, alpha, E):
        """Equal pressures with the work done at the final pressure."""
        p0 = self.props(alpha, E)["p"]
        ps = np.abs(p0).max()

        def resid(x):
            a, pi = x[:-1], x[-1] * ps
            p = self.props(a, E - pi * (a - alpha))["p"]
            return np.append((p - pi) / ps, a.sum() - 1.0)

        sol = root(resid, np.append(alpha, np.dot(alpha, p0) / ps), tol=1e-14)
        a, pi = sol.x[:-1], sol.x[-1] * ps
        return a, E - pi * (a - alpha)

    def thermal_equilibrium(self, alpha, E):
        T = self.common_temperature(alpha, E.sum(), self.props(alpha, E)["T"])
        return alpha, self.energy(alpha, T)

    def pte(self, alpha, E):
        q = self.props(alpha, E)
        ps, Ts, Etot = np.abs(q["p"]).max(), q["T"].mean(), E.sum()

        def resid(x):
            a, T = x[:-1], x[-1] * Ts
            q = self.props(a, self.energy(a, T))
            r = (q["p"][1:] - q["p"][0]) / ps
            return np.concatenate(
                (r, [a.sum() - 1.0, self.energy(a, T).sum() / Etot - 1])
            )

        a, T = self.thermal_equilibrium(alpha, E)
        T = self.props(a, T)["T"].mean() / Ts
        sol = root(resid, np.append(alpha, T), tol=1e-14)
        a, T = sol.x[:-1], sol.x[-1] * Ts
        return a, self.energy(a, T)

    def rhs(self, y, pressure, thermal, tau_p, tau_T):
        a, E = y[: self.n], y[self.n :]
        q = self.props(a, E)
        heat = np.zeros(self.n)
        if thermal == "rate":
            C = self.m * q["cv"]
            heat = C * (np.dot(C, q["T"]) / C.sum() - q["T"]) / tau_T
        if pressure == "rate":
            pi = np.dot(a, q["p"] / q["K"]) / np.dot(a, 1.0 / q["K"])
            da = a * (q["p"] - pi) / (q["K"] * tau_p)
        elif pressure == "equilibrium":
            # stay at equal pressures: dp_k = -K_k/alpha_k da_k + G_k/alpha_k heat_k
            dpi = np.dot(q["G"], heat / q["K"]) / np.dot(a, 1.0 / q["K"])
            da = (q["G"] * heat - a * dpi) / q["K"]
            pi = np.dot(a, q["p"])
        else:
            da, pi = np.zeros(self.n), 0.0
        return np.concatenate((da, heat - pi * da))

    def solve(self, t, pressure, thermal, tau_p=1.0, tau_T=1.0):
        """alpha_k(t), E_k(t) on the times t. Equilibria apply at t = 0."""
        a, E = self.alpha0.copy(), self.E0.copy()
        P, Th = pressure, thermal
        if P == "equilibrium" and Th == "equilibrium":
            a, E = self.pte(a, E)
        elif P == "equilibrium":
            a, E = self.pressure_equilibrium(a, E)
        elif Th == "equilibrium":
            a, E = self.thermal_equilibrium(a, E)
        steady = P != "rate" and Th != "rate"
        if steady:
            ys = np.tile(np.concatenate((a, E)), (len(t), 1))
        elif Th == "equilibrium":
            Etot, T = E.sum(), self.props(a, E)["T"]
            energy = lambda x: self.energy(x, self.common_temperature(x, Etot, T))

            def f(_, x):
                y = np.concatenate((x, energy(x)))
                return self.rhs(y, P, "frozen", tau_p, tau_T)[: self.n]

            sol = solve_ivp(
                f, (t[0], t[-1]), a, t_eval=t, method="LSODA", rtol=1e-11, atol=1e-14
            )
            ys = np.array([np.concatenate((x, energy(x))) for x in sol.y.T])
        else:
            sol = solve_ivp(
                lambda _, y: self.rhs(y, P, Th, tau_p, tau_T),
                (t[0], t[-1]),
                np.concatenate((a, E)),
                t_eval=t,
                method="LSODA",
                rtol=1e-11,
                atol=1e-14 * np.abs(np.concatenate((a, E))).max(),
            )
            ys = sol.y.T
        return ys[:, : self.n], ys[:, self.n :]


#
# Riot output
#
def load(problem_id, path="build/src"):
    import h5py
    from glob import glob
    from phdf import phdf

    dumps = sorted(glob(f"{path}/{problem_id}.out1.[0-9]*.phdf"))
    with h5py.File(dumps[0], "r") as f:
        text = f["Input"].attrs["File"]
        text = text.decode() if isinstance(text, bytes) else text
    inp = parse_input(text)
    nmat = len([b for b in inp if b.startswith("material") and b[8:].isdigit()])
    eos = [make_eos(inp[inp[f"material{m}"]["eos"]]) for m in range(nmat)]
    fields = ["c.c.mat.volume_fraction", "c.c.mat.rho", "c.c.mat.total_material_energy"]
    fields += ["c.m.pressure", "c.m.temperature", "c.m.rho", "c.m.sie"]
    out = {k: [] for k in fields + ["t", "E", "ke"]}
    for dump in dumps:
        d = phdf(dump)
        out["t"].append(d.Time)
        for k in fields:
            out[k].append(
                [d.Get(f"{k}_{m}", flatten=False).ravel() for m in range(nmat)]
            )
        out["E"].append(d.Get("c.c.bulk.total_energy", flatten=False).ravel())
        mom = d.Get("c.c.bulk.momentum", flatten=False).ravel()
        out["ke"].append(np.abs(mom).max())
    out = {k: np.array(v) for k, v in out.items()}
    out["input"] = inp
    # The initial state is the deck's; the first dump already has the closure applied
    r = inp["region0"]
    get = lambda name: np.array([float(r[f"{name}_{m}"]) for m in range(nmat)])
    alpha, rho, T = (
        get("c_c_mat_volume_fraction"),
        get("c_m_rho"),
        get("c_m_temperature"),
    )
    mass = alpha * rho
    E = [
        mass[m] * eos[m].InternalEnergyFromDensityTemperature(rho[m], T[m])
        for m in range(nmat)
    ]
    out["mixture"] = Mixture(eos, mass, alpha, np.array(E))
    return out


#
# Test cases
#
# (name, deck options, riot overrides, kind). The kind selects the reference:
#   "rate":  the continuous equations, to within an error proportional to dt / tau
#   "exact": the equilibria, and exact exponential heat exchange at frozen volumes
#   "stiff": tau = 1e-6 << dt, the equilibrium limit of the rate components
#   "pte":   PTE with the singularity solver, to its convergence in volume fraction
MODES = {"eq": "equilibrium", "ra": "rate", "fr": "frozen"}
DT = 0.01


def closure(P, T, **kw):
    args = [f"closure/pressure={MODES[P]}", f"closure/thermal={MODES[T]}"]
    return args + [f"{k.replace('__', '/')}={v}" for k, v in kw.items()]


CASES = []
for P in MODES:
    for T in MODES:
        CASES.append(
            (
                f"{P}_{T}",
                [],
                closure(P, T),
                "rate" if "ra" in (P, T) and P != "fr" else "exact",
            )
        )
STIFF = dict(closure__tau_p=1e-6, closure__tau_T=1e-6)
CASES += [
    ("ra_fr_stiff", [], closure("ra", "fr", **STIFF), "stiff"),
    ("ra_ra_stiff", [], closure("ra", "ra", **STIFF), "stiff"),
    ("fr_ra_stiff", [], closure("fr", "ra", **STIFF), "stiff"),
    ("ra_ra_cycle", [], closure("ra", "ra", closure__schedule="cycle"), "rate"),
    ("eq_eq_cycle", [], closure("eq", "eq", closure__schedule="cycle"), "exact"),
    ("ra_ra_fixed", [], closure("ra", "ra", physics__fixed_fluid="true"), "rate"),
    ("eq_eq_fixed", [], closure("eq", "eq", physics__fixed_fluid="true"), "exact"),
    ("ra_ra_rk1", [], closure("ra", "ra", parthenon__time__integrator="rk1"), "rate"),
    (
        "eq_eq_general",
        [],
        closure("eq", "eq", materials__use_general_pte="true"),
        "pte",
    ),
    ("ra_ra_3mat", ["--nmat", "3"], closure("ra", "ra"), "rate"),
    ("eq_eq_3mat", ["--nmat", "3"], closure("eq", "eq"), "exact"),
    ("ra_ra_be", ["--eos", "gruneisen"], closure("ra", "ra"), "rate"),
    ("eq_fr_be", ["--eos", "gruneisen"], closure("eq", "fr"), "exact"),
    ("eq_eq_be", ["--eos", "gruneisen"], closure("eq", "eq"), "pte"),
]


def problem_id(name):
    return "closure_" + name


# Run riot
def run(**kwargs):
    import scripts.utils.riot as riot

    decks = []
    for _, deck, _, _ in CASES:
        if deck not in decks:
            decks.append(deck)
    for deck in decks:
        logger.debug(f"Generating input {file_id} {' '.join(deck)}")
        riot.generate(file_id + ".py", deck)
        for name, d, args, _ in CASES:
            if d != deck:
                continue
            logger.debug(f"Running {name}")
            args = [f"parthenon/job/problem_id={problem_id(name)}"] + args
            riot.mpirun(1, file_id + ".rin", args)


def check(name, kind, out):
    """Largest errors of the run against its reference and the conservation laws."""
    mx = out["mixture"]
    inp = out["input"]["closure"]
    P, T = inp["pressure"], inp["thermal"]
    t = out["t"]
    a = out["c.c.mat.volume_fraction"][:, :, 0]
    E = out["c.c.mat.total_material_energy"][:, :, 0]
    if kind == "stiff":
        # The rate components reach their equilibrium within the first step
        ref = lambda x: "equilibrium" if x == "rate" else x
        a_ref, E_ref = mx.solve(t, ref(P), ref(T))
        a, E, a_ref, E_ref = a[1:], E[1:], a_ref[1:], E_ref[1:]
    else:
        a_ref, E_ref = mx.solve(
            t, P, T, float(inp.get("tau_p", 1)), float(inp.get("tau_T", 1))
        )
    da = np.abs(a - a_ref).max()
    dE = np.abs(E - E_ref).max() / E_ref.sum(1).max()
    if kind == "rate":
        da /= np.abs(a_ref - a_ref[0]).max()
    alpha = out["c.c.mat.volume_fraction"]
    cons = max(
        np.abs(alpha.sum(1) - 1).max(),
        np.abs(out["c.c.mat.rho"][:, :, 0] / mx.m - 1).max(),
        np.abs(out["E"][:, 0] / mx.E0.sum() - 1).max(),
        np.abs(alpha - alpha[..., :1]).max(),
        out["ke"].max(),
    )
    return da, dE, cons


# Analyze outputs
def analyze():
    import importlib
    import sys
    import scripts.utils.riot as riot

    sys.path.insert(0, riot.singularity_path)
    importlib.invalidate_caches()
    logger.debug("Analyzing test " + __name__)
    # Volume fractions relative to their excursion for rate, energies relative to the
    # total. Rate errors are first order in dt / tau.
    tolerance = {
        "rate": (0.5 * DT, 0.05 * DT),
        "exact": (1e-9, 1e-9),
        "stiff": (1e-8, 1e-8),
        "pte": (1e-8, 1e-9),
    }
    status = True
    print(f"  {'case':16s} {'kind':6s} {'alpha':>10s} {'energy':>10s} {'conserv':>10s}")
    for name, _, _, kind in CASES:
        da, dE, cons = check(name, kind, load(problem_id(name)))
        ok = da <= tolerance[kind][0] and dE <= tolerance[kind][1] and cons <= 1e-12
        print(
            f"  {name:16s} {kind:6s} {da:10.3e} {dE:10.3e} {cons:10.3e} {'' if ok else 'FAIL'}"
        )
        if not ok:
            logger.warning(f"closure: {name} exceeds its tolerance")
            status = False
    return status
