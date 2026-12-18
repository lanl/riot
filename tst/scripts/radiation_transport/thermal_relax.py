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

# Regression test: matter-radiation thermal relaxation in a uniform, periodic medium with
# constant gray absorption opacities sigma_m = rhobar_m kappa_m,
#   dE_r/dt = c sum_m sigma_m (a T_m^4 - E_r),  C_m dT_m/dt = -c sigma_m (a T_m^4 - E_r)
# With a common temperature (PTE), C dT/dt = -c sigma (a T^4 + C T - U) integrates in
# closed form.  With separate material temperatures the equilibrium is exact and the
# relaxation is integrated to round-off.

import logging
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

logger = logging.getLogger("riot" + __name__[7:])

file_id = "radiation_transport/thermal_relax"


#
# Reference solutions
#
def equilibrium_temperature(C, a, U):
    """The positive root of a T^4 + C T = U."""
    return brentq(lambda T: a * T**4 + C * T - U, 0.0, max(U / C, (U / a) ** 0.25))


def common_temperature(t, C, sigma, a, c, U, T0):
    """T(t) of C dT/dt = -c sigma P(T), P = a T^4 + C T - U, by partial fractions:
    c sigma t / C = -sum_i [ln(T - r_i) - ln(T0 - r_i)] / P'(r_i)."""
    r = np.roots([a, 0.0, 0.0, C, -U]).astype(complex)
    dP = 4 * a * r**3 + C
    Teq = equilibrium_temperature(C, a, U)

    def elapsed(T):
        s = -np.sum((np.log(T - r) - np.log(T0 - r)) / dP)
        return C * s.real / (c * sigma)

    # elapsed grows monotonically from 0 at T0 and diverges at Teq
    near = Teq + 1e-14 * (T0 - Teq)
    T = np.full(len(t), Teq)
    for i, ti in enumerate(t):
        if ti <= 0.0:
            T[i] = T0
        elif elapsed(near) > ti:
            T[i] = brentq(lambda T: elapsed(T) - ti, near, T0, xtol=1e-16, rtol=1e-15)
    return T


def separate_temperatures(t, C, sigma, a, c, Er0, T0):
    """E_r(t), T_m(t) with every material emitting at its own temperature."""
    C, sigma = np.asarray(C), np.asarray(sigma)

    def rhs(_, y):
        Er, T = y[0], y[1:]
        q = c * sigma * (a * T**4 - Er)
        return np.concatenate(([q.sum()], -q / C))

    sol = solve_ivp(
        rhs,
        (t[0], t[-1]),
        np.concatenate(([Er0], T0)),
        t_eval=t,
        method="LSODA",
        rtol=1e-12,
        atol=1e-15,
    )
    return sol.y[0], sol.y[1:].T


#
# Riot output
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
    diffusion = "diffusion" in inp
    radiation = "rmg.Egroup" if diffusion else "c.c.rad.moments"
    out = {"t": [], "Er": [], "T": [], "E": [], "ke": []}
    for dump in dumps:
        d = phdf(dump)
        get = lambda name: d.Get(name, flatten=False).ravel()
        out["t"].append(d.Time)
        out["Er"].append(get(radiation))
        out["T"].append([get(f"c.m.temperature_{m}") for m in range(nmat)])
        out["E"].append(
            [get(f"c.c.mat.total_material_energy_{m}") for m in range(nmat)]
        )
        out["ke"].append(np.abs(get("c.c.bulk.momentum")).max())
    out = {k: np.array(v) for k, v in out.items()}

    # The deck's materials and initial state
    r = inp["region0"]
    f = lambda blk, k: float(inp[blk][k])
    alpha = np.array([float(r[f"c_c_mat_volume_fraction_{m}"]) for m in range(nmat)])
    rho = np.array([float(r[f"c_m_rho_{m}"]) for m in range(nmat)])
    mass = alpha * rho
    out["C"] = mass * np.array([f(f"material{m}", "Cv") for m in range(nmat)])
    out["sigma"] = mass * np.array([f(f"material{m}", "kappa_a") for m in range(nmat)])
    out["T0"] = np.array([float(r[f"c_m_temperature_{m}"]) for m in range(nmat)])
    if diffusion:
        out["a"] = f("diffusion", "a_radiation")
        out["c"] = f("diffusion", "c_light")
    else:
        out["a"] = f("radiation_transport", "arad")
        out["c"] = f("radiation_transport", "c")
    closure = inp.get("closure", {})
    out["separate"] = closure.get("thermal", "equilibrium") != "equilibrium"
    out["input"] = inp
    return out


def reference(out, t=None):
    """E_r(t) and T_m(t) of the deck, from its initial state."""
    t = out["t"] if t is None else t
    C, sigma, a, c, T0 = out["C"], out["sigma"], out["a"], out["c"], out["T0"]
    U = np.dot(C, T0)
    if out["separate"]:
        return separate_temperatures(t, C, sigma, a, c, 0.0, T0)
    # Thermal equilibrium of the ideal gases at initialization
    T = common_temperature(t, C.sum(), sigma.sum(), a, c, U, U / C.sum())
    return U - C.sum() * T, np.tile(T[:, None], (1, len(C)))


#
# Test cases
#
# (name, deck options, riot overrides, radiation substeps per dt)
DT = 0.01
JACOBI = ["radiation_transport/do_jacobi=true", "radiation_transport/do_explicit=false"]
EXPLICIT = [
    "radiation_transport/do_jacobi=false",
    "radiation_transport/do_explicit=true",
]
SEPARATE = ["closure/pressure=frozen", "closure/thermal=frozen"]
CASES = []
for solver, args in [("jacobi", JACOBI), ("explicit", EXPLICIT)]:
    CASES += [
        (f"{solver}_one", ["--nmat", "1"], args, 1),
        (f"{solver}_two_pte", ["--nmat", "2"], args, 1),
        (f"{solver}_two_sep", ["--nmat", "2"], args + SEPARATE, 1),
    ]
CASES.append(
    (
        "explicit_two_sep_sub4",
        ["--nmat", "2"],
        EXPLICIT + SEPARATE + ["radiation_transport/cfl=0.01"],
        4,
    )
)


def problem_id(name):
    return "thermal_relax_" + name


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


def check(out):
    """Largest error against the reference, energy drift, distance from equilibrium."""
    Er, T = reference(out)
    err = max(np.abs(out["T"][:, :, 0] - T).max(), np.abs(out["Er"][:, 0] - Er).max())
    U = np.dot(out["C"], out["T0"])
    drift = np.abs(out["Er"][:, 0] + out["E"][:, :, 0].sum(1) - U).max() / U
    Teq = equilibrium_temperature(out["C"].sum(), out["a"], U)
    end = np.abs(out["T"][-1] - Teq).max()
    spread = max(
        np.abs(out["T"] - out["T"][..., :1]).max(),
        np.abs(out["Er"] - out["Er"][:, :1]).max(),
        out["ke"].max(),
    )
    return err, drift, end, spread


# Analyze outputs
def analyze():
    logger.debug("Analyzing test " + __name__)
    status = True
    print(
        f"  {'case':22s} {'error':>10s} {'bound':>10s} {'energy':>10s} {'T-Teq':>10s} {'spread':>10s}"
    )
    for name, _, _, substeps in CASES:
        out = load(problem_id(name))
        err, drift, end, spread = check(out)
        # Backward-Euler coupling: first order in the coupling rate times the step
        bound = 0.25 * out["c"] * out["sigma"].sum() * DT / substeps
        ok = err <= bound and drift <= 1e-11 and end <= 1e-6 and spread <= 1e-14
        print(
            f"  {name:22s} {err:10.3e} {bound:10.3e} {drift:10.3e} {end:10.3e} {spread:10.3e} {'' if ok else 'FAIL'}"
        )
        if not ok:
            logger.warning(f"thermal_relax: {name} exceeds its tolerance")
            status = False
    return status
