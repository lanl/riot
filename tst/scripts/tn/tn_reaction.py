# ========================================================================================
#  (C) (or copyright) 2023-2026. Triad National Security, LLC. All rights reserved.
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

# Regression test based on artificial TN reactions. The DT fuel alone is checked against
# the analytic burn. The same fuel sharing the cell with an inert gas of negligible heat
# capacity, with frozen pressure and thermal relaxation and the same time steps, keeps
# the volume, density, heating and so burn of the fuel alone, to round-off.

# Modules
import logging
import numpy as np
import scripts.utils.riot as riot
from phdf import phdf

logger = logging.getLogger("riot" + __name__[7:])  # set logger name

drho_tol = 1.0e-14
iso_tol = np.array([2.0e-6, 2.0e-7, 5.0e-5, 5.0e-5])
roundoff_tol = 1.0e-12

file_id = "tn/tn_test"
ALPHA = 0.4
FROZEN = ["closure/pressure=frozen", "closure/thermal=frozen"]
# (name, deck options, closure)
CASES = [("pure", ["--alpha", "1.0"], []), ("mixed", ["--alpha", str(ALPHA)], FROZEN)]


def problem_id(name):
    return "tn_reaction_" + name


# Run riot
def run(**kwargs):
    for name, deck, closure in CASES:
        logger.debug(f"Generating input {file_id} {' '.join(deck)}")
        riot.generate(file_id + ".py", deck)
        logger.debug(f"Running {name}")
        arguments = [
            "parthenon/time/nlim=100",
            "parthenon/time/dt_force=2.0e-10",
            f"parthenon/job/problem_id={problem_id(name)}",
        ]
        riot.mpirun(1, file_id + ".rin", arguments + closure)


def load(name, tag="final"):
    data = phdf(f"build/src/{problem_id(name)}.out1.{tag}.phdf")
    get = lambda field: data.Get(field, False, False)[0, ..., 0, 0, :]
    return dict(
        time=data.Time,
        rho=get("c.c.mat.rho_0")[0],
        iso=get("c.c.mat.iso_0"),
        alpha=get("c.c.mat.volume_fraction_0")[0],
        T=get("c.m.temperature_0")[0],
    )


def analytic():
    """The fuel alone against the burn at the initial rate."""
    status = True
    out = [load("pure", "%05d" % i if i <= 9 else "final") for i in range(11)]
    times = np.array([o["time"] for o in out])
    rho = np.array([o["rho"][0] for o in out])
    iso = np.array([o["iso"][:, 0] for o in out]).T
    masses_amu = np.array([1.00866, 2.0141, 3.0155, 4.0026])
    masses_cgs = masses_amu * 1.660538921e-24
    rate = masses_amu[1] * masses_amu[2] * 5e26 * np.array([1, -1, -1, 1])
    mass_init = np.array([0, masses_amu[1], masses_amu[2], 0])
    mass_true = np.array([mass_init + rate * masses_cgs * t for t in times]).T
    # The material isotopes are D, T, alpha, n
    true = mass_true[[1, 2, 3, 0]]
    drho = np.max(np.abs(iso.sum(0) - rho) / rho)
    if drho > drho_tol:
        logger.warning(
            f"Isotope masses do not sum to the material density: {drho:g} tol {drho_tol:g}"
        )
        status = False
    tiny = np.finfo(float).eps
    errs = np.abs(iso - true) / (true + tiny)
    for s in range(4):
        idx = np.argmax(errs[s])
        if errs[s, idx] > iso_tol[s]:
            logger.warning(
                f"Isotope {s} does not match the exact solution: idx {idx} value "
                f"{iso[s, idx]:g} true {true[s, idx]:g} err {errs[s, idx]:g} "
                f"tol {iso_tol[s]:g}"
            )
            status = False
    return status


def mixture():
    """The mixed fuel against the fuel alone."""
    pure, mixed = load("pure"), load("mixed")
    status = pure["time"] == mixed["time"]
    if not status:
        logger.warning(f"Final times differ: {pure['time']} {mixed['time']}")
    errs = {
        "fuel volume fraction": np.abs(mixed["alpha"] / ALPHA - 1.0).max(),
        "fuel isotopes": (
            np.abs(mixed["iso"] / mixed["alpha"] - pure["iso"]) / pure["iso"]
        ).max(),
        "fuel temperature": np.abs(mixed["T"] / pure["T"] - 1.0).max(),
    }
    for what, err in errs.items():
        print(f"  mixed vs alone: {what} {err:.3e} (bound {roundoff_tol:.0e})")
        if not err <= roundoff_tol:
            logger.warning(f"The mixed {what} differs from the fuel alone")
            status = False
    return status


# Analyze outputs
def analyze():
    logger.debug("Analyzing test " + __name__)
    return analytic() & mixture()
