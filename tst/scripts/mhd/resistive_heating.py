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

#
# Regression test for the resistive Poynting flux: B_y = B0 + b1 sin(2 pi x) diffuses
# with B0 = 100 b1, so the internal energy gained in each cell is the Ohmic heating
# eta J^2 only if the energy flux carries eta J x B; without it the gain is about 120
# times larger and antisymmetric. Checks the heating profile against eta J^2 and that
# the total energy is conserved, explicitly and implicitly. With ionization the heating
# goes to the electrons: the electron energy gain is checked against eta J^2, and the ion
# energy (internal less electron) is unchanged, to round-off in the implicit step, which
# deposits the change of total less magnetic energy, and to truncation error explicitly.
# A smoke test of the Spitzer model repeats the implicit ionized check in CGS units with
# the diffusivity from the output.
# Only meaningful in a UniformCartesian build; skipped otherwise.

# Modules
import logging
import os
import sys
import numpy as np
import scripts.utils.riot as riot

sys.path.insert(
    0,
    "../external/parthenon/scripts/python/packages/parthenon_tools/parthenon_tools",
)
from phdf import phdf

sys.path[:0] = [riot.riot_input_path, riot.singularity_path, "../inputs/mhd"]
from resistive_heating import ohmic_heating

logger = logging.getLogger("riot" + __name__[7:])  # set logger name

nranks = 1
# Generator arguments, the diffusivity (None: the Spitzer value, read from the output),
# b1, max |du - eta J^2 dt| / max eta J^2 dt, and with ionization max |du_ion| over the
# same. Measured heating errors are 2.5e-3 (explicit), 1.6e-3 (explicit, ionized) and
# 4.0e-3 (implicit, the first order time error of 100 backward Euler steps). The ion
# energy changes by 9.5e-4 of the heating explicitly and by round-off implicitly. The
# Spitzer run is in CGS units, fully ionized hydrogen at 1e7 K, where the heating is
# 4e-8 of the thermal energy, so its round-off ion energy change is 3e-8 of the heating.
IMPLICIT = ["--implicit", "--fixed_fluid"]
SPITZER = ["--spitzer", "--eta", "1.0", "--rho", "1.0e-3", "--b0", "1.0e5"]
SPITZER += ["--b1", "1.0e3", "--tlim", "1.0e-5"]
RUNS = {
    "resistive_heating_explicit": ([], 0.01, 0.01, 5.0e-3, None),
    "resistive_heating_implicit": (IMPLICIT, 0.01, 0.01, 8.0e-3, None),
    "resistive_heating_explicit_ion": (["--ionization"], 0.01, 0.01, 5.0e-3, 2.0e-3),
    "resistive_heating_implicit_ion": (
        IMPLICIT + ["--ionization"],
        0.01,
        0.01,
        8.0e-3,
        1.0e-9,
    ),
    "resistive_heating_spitzer": (IMPLICIT + SPITZER, None, 1.0e3, 8.0e-3, 1.0e-6),
}


# Run riot
def run(**kwargs):
    for problem_id, (args, *_) in RUNS.items():
        logger.debug("Generating input " + __name__ + " " + problem_id)
        riot.generate("mhd/resistive_heating.py", args)
        # Parthenon appends to an existing history file, so remove one left by a
        # previous run in a reused build directory
        hst = "build/src/" + problem_id + ".out0.hst"
        if os.path.exists(hst):
            os.remove(hst)
        logger.debug("Runnning test " + __name__ + " " + problem_id)
        riot.mpirun(
            nranks,
            "mhd/resistive_heating.rin",
            ["parthenon/job/problem_id=" + problem_id],
        )


def along_x(data, var):
    """var in the cells along x, sorted by x"""
    x = np.concatenate([data.x[b] for b in range(data.NumBlocks)])
    q = data.Get(var, flatten=False)
    q = np.concatenate([q[n].ravel() for n in range(data.NumBlocks)])
    order = np.argsort(x)
    return x[order], q[order]


# Analyze outputs
def analyze():
    logger.debug("Analyzing test " + __name__)
    analyze_status = True
    for problem_id, (_, eta, b1, max_err, max_ion) in RUNS.items():
        data0 = phdf("build/src/" + problem_id + ".out1.00000.phdf")
        if data0.Coordinates != "UniformCartesian":
            logger.warning(
                "Skipping " + __name__ + " in a " + data0.Coordinates + " build"
            )
            return True
        data = phdf("build/src/" + problem_id + ".out1.final.phdf")
        x, u0 = along_x(data0, "c.c.bulk.internal_energy")
        _, u1 = along_x(data, "c.c.bulk.internal_energy")
        _, e0 = along_x(data0, "c.c.bulk.total_material_energy")
        _, e1 = along_x(data, "c.c.bulk.total_material_energy")
        if eta is None:
            # Uniform, as the heating is negligible next to the thermal energy
            _, deta = along_x(data, "c.c.bulk.Deta")
            eta = deta.mean()
            logger.debug("{0}: Spitzer diffusivity {1:g}".format(problem_id, eta))
        heating = ohmic_heating(x, data.Time, eta, b1)
        if max_ion is not None:
            _, ue0 = along_x(data0, "c.c.bulk.electron_internal_energy")
            _, ue1 = along_x(data, "c.c.bulk.electron_internal_energy")
            dion = np.abs((u1 - ue1) - (u0 - ue0)).max() / heating.max()
            logger.debug("{0}: ion energy change {1:g}".format(problem_id, dion))
            if not dion <= max_ion:
                logger.warning(
                    "{0}: ion energy changed by {1:g} > {2:g}".format(
                        problem_id, dion, max_ion
                    )
                )
                analyze_status = False
            u0, u1 = ue0, ue1
        err = np.abs(u1 - u0 - heating).max() / heating.max()
        logger.debug("{0}: heating error {1:g}".format(problem_id, err))
        if not err <= max_err:
            logger.warning(
                "{0}: heating error {1:g} > {2:g}".format(problem_id, err, max_err)
            )
            analyze_status = False
        # Uniform cells, so the total energy is the mean over the cells
        de = abs(e1.mean() - e0.mean()) / e0.mean()
        logger.debug("{0}: total energy change {1:g}".format(problem_id, de))
        if not de <= 1.0e-14:
            logger.warning("{0}: total energy changed by {1:g}".format(problem_id, de))
            analyze_status = False
    return analyze_status
