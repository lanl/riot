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

# Regression test for Helmholtz EOS + hydro coupling: advect a contact discontinuity in
# pressure equilibrium once through a periodic box. Two variants:
#   uniform: density step, uniform composition (C-12)
#   jump:    uniform density, He-4/C-12 composition step tracked as isotopes
# Checks that the initial state is in pressure equilibrium (pgen and fill agree on the
# composition), that pressure and velocity stay uniform, and that the density
# (uniform) or composition (jump) profile returns to its initial position.
# Skipped unless Riot was built with -DSINGULARITY_USE_HELMHOLTZ=ON.

# Modules
import logging
import numpy as np
import scripts.utils.riot as riot
from phdf import phdf

logger = logging.getLogger("riot" + __name__[7:])  # set logger name

nranks = 1
problem_id = "helmholtz_contact"
variants = ["uniform", "jump"]
P0 = 1.0e16
v0 = 1.0e8

# Tolerances are based on a reference run, set above the errors measured
# at nx = 64 (rk2, plm, cfl = 0.8). Absolute for the He mass fraction (step
# amplitude 1), relative otherwise.
TOLS = {
    "uniform": {
        "initial pressure": 5.0e-13,
        "pressure": 7.5e-3,
        "velocity": 5.0e-3,
        "mass": 1.0e-15,
        "density L1": 3.0e-2,
        "density L1 (half crossing)": 2.5e-2,
    },
    "jump": {
        "initial pressure": 5.0e-13,
        "pressure": 3.0e-4,
        "velocity": 2.5e-4,
        "mass": 1.0e-15,
        "density L1": 1.0e-4,
        "density L1 (half crossing)": 1.5e-4,
        "He fraction L1": 6.0e-2,
        "He fraction L1 (half crossing)": 5.0e-2,
    },
}


SKIP_MSG = (
    "SKIPPED (not run): Riot was built without the Helmholtz EOS. Run with "
    "--cmake=-DSINGULARITY_USE_HELMHOLTZ=ON (and without --reuse_build of an older "
    "build) to enable this test."
)


def helmholtz_enabled():
    try:
        with open("build/CMakeCache.txt") as f:
            return "SINGULARITY_USE_HELMHOLTZ:BOOL=ON" in f.read()
    except OSError:
        return False


# Run riot
def run(**kwargs):
    if not helmholtz_enabled():
        logger.warning(__name__ + ": " + SKIP_MSG)
        return
    for variant in variants:
        logger.debug("Generating input " + __name__ + " (" + variant + ")")
        riot.generate("helmholtz_contact.py", ["--composition", variant])
        logger.debug("Running test " + __name__ + " (" + variant + ")")
        arguments = ["parthenon/job/problem_id=" + problem_id + "_" + variant]
        riot.mpirun(nranks, "helmholtz_contact.rin", arguments)


def fields(d, variant):
    out = dict(
        t=d.Time,
        dx=(d.xf[0][1:] - d.xf[0][:-1]).mean(),
        rho=d.Get("c.c.bulk.rho", flatten=False).ravel(),
        vx=d.Get("c.c.bulk.velocity", flatten=False)[:, 0].ravel(),
        P=d.Get("c.c.bulk.pressure", flatten=False).ravel(),
        T=d.Get("c.c.bulk.temperature", flatten=False).ravel(),
    )
    if variant == "jump":
        iso = d.Get("c.c.mat.iso_0", flatten=False)
        he = iso[:, 0].ravel()
        out["X_he"] = he / (he + iso[:, 1].ravel())
    return out


def analyze_variant(variant):
    pid = problem_id + "_" + variant
    init = fields(phdf("build/src/" + pid + ".out1.00000.phdf"), variant)
    # output 2 is at about half a crossing (output dt = tlim / 4)
    half = fields(phdf("build/src/" + pid + ".out1.00002.phdf"), variant)
    final = fields(phdf("build/src/" + pid + ".out1.final.phdf"), variant)

    # Exact solution: the initial profile translated by v0 * t (periodic). At half a
    # crossing this differs from the initial profile, so a profile that is not
    # advected at all fails here (at a full crossing it would coincide again).
    def shifted(q, t):
        return np.roll(q, int(round(v0 * t / init["dx"])))

    if not all(np.isfinite(np.asarray(a)).all() for a in final.values()):
        logger.warning(f"{variant}: non-finite values in final state")
        return False

    errors = {
        "initial pressure": np.abs(init["P"] / P0 - 1.0).max(),
        "pressure": np.abs(final["P"] / P0 - 1.0).max(),
        "velocity": np.abs(final["vx"] / v0 - 1.0).max(),
        "mass": np.abs(final["rho"].sum() / init["rho"].sum() - 1.0),
        "density L1": np.abs(final["rho"] - init["rho"]).mean() / init["rho"].mean(),
        "density L1 (half crossing)": np.abs(
            half["rho"] - shifted(init["rho"], half["t"])
        ).mean()
        / init["rho"].mean(),
    }
    if variant == "jump":
        errors["He fraction L1"] = np.abs(final["X_he"] - init["X_he"]).mean()
        errors["He fraction L1 (half crossing)"] = np.abs(
            half["X_he"] - shifted(init["X_he"], half["t"])
        ).mean()

    status = True
    for name, err in errors.items():
        tol = TOLS[variant][name]
        logger.debug(f"{variant}: {name} error = {err:.3e} (tol = {tol:.1e})")
        if err > tol:
            logger.warning(
                f"{variant}: {name} error {err:.3e} exceeds tolerance {tol:.1e}"
            )
            status = False
    return status


# Analyze outputs
def analyze():
    if not helmholtz_enabled():
        logger.warning(__name__ + ": " + SKIP_MSG)
        return True
    logger.debug("Analyzing test " + __name__)
    # analyze every variant (no short-circuit), so all failures are reported
    results = [analyze_variant(variant) for variant in variants]
    return all(results)
