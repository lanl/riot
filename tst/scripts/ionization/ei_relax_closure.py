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

# Regression test: electron-ion temperature relaxation of a uniform, fully ionized,
# multi-material medium.  The ions of material m exchange with the common electrons,
#   C_i,m dT_m/dt = -k_m (T_m - T_e),  C_e dT_e/dt = sum_m k_m (T_m - T_e),
# k_m = C_e,m / tau_m, with a constant tau or the Landau-Spitzer tau_m(T_e, T_m) of each
# material.  With a common ion temperature (PTE) the ion temperatures are tied.

import logging
import numpy as np
from scipy.integrate import solve_ivp

logger = logging.getLogger("riot" + __name__[7:])

file_id = "ionization/ei_relax_closure"

# riot's coupling constants (cgs)
ME = 9.10938e-28
HBAR = 1.05457266e-27
KB = 1.3807e-16
AMU = 1.66054e-24
QE4 = 5.308416e-38
KB_OV_4PIQE2 = 47.687766911236956
QE2_OV_3KB = 5.562395886144709e-4
KBEV = 8.617333262e-5


#
# Reference solutions
#
def tau_landau_spitzer(Te, Ti, rho, A, Z):
    """Blancard et al. (2013) with the Brysk Coulomb logarithm, as in riot."""
    mi = A * AMU
    ni = rho / mi
    bmax = np.sqrt(KB_OV_4PIQE2 * Te / (Z * ni + 1e-15))
    bmin = np.maximum(QE2_OV_3KB * Z / Te, 0.5 * HBAR / np.sqrt(3.0 * KB * Te * ME))
    clog = np.maximum(1.0, np.log(bmax / (bmin + 1e-15)))
    rate = 8.0 * np.sqrt(2.0 * np.pi) * ni * Z * Z * QE4 / (3.0 * ME * mi)
    rate *= clog * (KB * Te / ME + KB * Ti / mi) ** -1.5
    return 1.0 / (rate + 1e-15)


def relax(t, out, Te0, Ti0):
    """T_e(t) and T_m(t) from T_e0, T_m0."""
    Ci, Ce, tau, pte = out["Ci"], out["Ce"], out["tau"], out["pte"]

    def rhs(_, y):
        Te, Ti = y[0], y[1:]
        k = Ce / tau(Te, Ti)
        q = k * (Ti - Te)
        if pte:
            return np.concatenate(
                ([q.sum() / Ce.sum()], -np.full(len(Ti), q.sum() / Ci.sum()))
            )
        return np.concatenate(([q.sum() / Ce.sum()], -q / Ci))

    sol = solve_ivp(
        rhs,
        (t[0], t[-1]),
        np.concatenate(([Te0], Ti0)),
        t_eval=t,
        method="LSODA",
        rtol=1e-12,
        atol=1e-6,
    )
    return sol.y[0], sol.y[1:].T


def reference(out, t=None):
    """T_e(t), T_m(t) of the deck, from its initial state."""
    t = out["t"] if t is None else t
    Ti0 = out["Ti0"]
    if out["pte"]:
        # The ion temperatures equilibrate at initialization
        Ti0 = np.full(len(Ti0), np.dot(out["Ci"], Ti0) / out["Ci"].sum())
    return relax(t, out, out["Te0"], Ti0)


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
    out = {"t": [], "Te": [], "T": [], "E": [], "ue": [], "zbar": [], "ke": []}
    for dump in dumps:
        d = phdf(dump)
        get = lambda name: d.Get(name, flatten=False).ravel()
        out["t"].append(d.Time)
        out["Te"].append(get("c.c.bulk.electron_temperature"))
        out["T"].append([get(f"c.m.temperature_{m}") for m in range(nmat)])
        out["E"].append(
            [get(f"c.c.mat.total_material_energy_{m}") for m in range(nmat)]
        )
        out["ue"].append(get("c.c.bulk.electron_internal_energy"))
        out["zbar"].append([get(f"c.c.mat.ionization_zbar_{m}") for m in range(nmat)])
        out["ke"].append(np.abs(get("c.c.bulk.momentum")).max())
    out = {k: np.array(v) for k, v in out.items()}

    # The deck's materials and initial state
    r = inp["region0"]
    eos = [inp[inp[f"material{m}"]["eos"]] for m in range(nmat)]
    A = np.array([float(e["mean_atomic_mass"]) for e in eos])
    Z = np.array([float(e["mean_atomic_number"]) for e in eos])
    Cv = np.array([float(e["Cv"]) for e in eos])
    alpha = np.array([float(r[f"c_c_mat_volume_fraction_{m}"]) for m in range(nmat)])
    rho = np.array([float(r[f"c_m_rho_{m}"]) for m in range(nmat)])
    out["Ci"] = alpha * rho * Cv / (1.0 + Z)
    out["Ce"] = alpha * rho * Cv * Z / (1.0 + Z)
    out["Ti0"] = np.array([float(r[f"c_m_temperature_{m}"]) for m in range(nmat)])
    out["Te0"] = float(r["c_c_bulk_electron_temperature"])
    closure = inp.get("closure", {})
    out["pte"] = closure.get("thermal", "equilibrium") == "equilibrium"
    if out["pte"]:
        # Equal ion pressures at a common ion temperature: alpha by ion number
        n = alpha * rho / A
        rho = alpha * rho / (n / n.sum())
    ion = inp["ionization"]
    if ion.get("electron_ion_coupling_model", "landau_spitzer") == "constant":
        tau0 = float(ion["tau_ei"])
        out["tau"] = lambda Te, Ti: np.full(nmat, tau0)
    else:
        out["tau"] = lambda Te, Ti: tau_landau_spitzer(Te, Ti, rho, A, Z)
    out["input"] = inp
    return out


def stiffness(out):
    """The fastest relaxation rate of the coupling at t = 0."""
    Ti0 = out["Ti0"]
    Ce, Ci = out["Ce"].sum(), out["Ci"]
    if out["pte"]:
        Ti0 = np.full(len(Ti0), np.dot(Ci, Ti0) / Ci.sum())
    k = out["Ce"] / out["tau"](out["Te0"], Ti0)
    if out["pte"]:
        return k.sum() * (1.0 / Ce + 1.0 / Ci.sum())
    n = len(k)
    J = np.zeros((n + 1, n + 1))
    J[0, 0], J[0, 1:] = -k.sum() / Ce, k / Ce
    J[1:, 0] = k / Ci
    J[1:, 1:] = np.diag(-k / Ci)
    return np.abs(np.linalg.eigvals(J)).max()


#
# Test cases
#
# (name, deck options, riot overrides, kind). The kind selects the tolerance:
#   "exact": exponential integration of constant coefficients, to the reference
#   "rate":  first order, in the fastest relaxation rate times dt
DT = 1.0e-13
SEPARATE = ["closure/pressure=frozen", "closure/thermal=frozen"]
LS = ["ionization/electron_ion_coupling_model=landau_spitzer"]
CASES = [
    ("constant_one", ["--nmat", "1"], [], "exact"),
    ("constant_two_pte", ["--nmat", "2"], [], "exact"),
    ("constant_two_sep", ["--nmat", "2"], SEPARATE, "rate"),
    ("ls_one", ["--nmat", "1"], LS, "rate"),
    ("ls_two_pte", ["--nmat", "2"], LS, "rate"),
    ("ls_two_pte_cycle", ["--nmat", "2"], LS + ["closure/schedule=cycle"], "rate"),
    ("ls_two_sep", ["--nmat", "2"], LS + SEPARATE, "rate"),
]


def problem_id(name):
    return "ei_relax_closure_" + name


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
    """Largest error against the reference, energy drift, spread over the cells."""
    Te, T = reference(out)
    err = (
        max(np.abs(out["T"][:, :, 0] - T).max(), np.abs(out["Te"][:, 0] - Te).max())
        / out["Te0"]
    )
    E = out["E"][:, :, 0].sum(1) + out["ue"][:, 0]
    drift = np.abs(E / E[0] - 1.0).max()
    spread = (
        max(
            np.abs(out["T"] - out["T"][..., :1]).max(),
            np.abs(out["Te"] - out["Te"][:, :1]).max(),
        )
        / out["Te0"]
    )
    return err, drift, max(spread, out["ke"].max())


# Analyze outputs
def analyze():
    logger.debug("Analyzing test " + __name__)
    status = True
    print(
        f"  {'case':18s} {'error':>10s} {'bound':>10s} {'energy':>10s} {'spread':>10s}"
    )
    for name, _, _, kind in CASES:
        out = load(problem_id(name))
        err, drift, spread = check(out)
        bound = 1e-10 if kind == "exact" else 0.25 * stiffness(out) * DT
        ok = err <= bound and drift <= 1e-12 and spread <= 1e-14
        print(
            f"  {name:18s} {err:10.3e} {bound:10.3e} {drift:10.3e} {spread:10.3e} {'' if ok else 'FAIL'}"
        )
        if not ok:
            logger.warning(f"ei_relax_closure: {name} exceeds its tolerance")
            status = False
    return status
