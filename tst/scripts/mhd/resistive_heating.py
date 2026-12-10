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
# the total energy is conserved, explicitly and implicitly. Only meaningful in a
# UniformCartesian build; skipped otherwise.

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
ETA = 0.01
B1 = 0.01
SPITZER_ETA = 4.0e4
SPITZER_B1 = 1.0e5
# (problem_id, generator arguments, max |du - eta J^2 dt| / max eta J^2 dt). Measured
# errors are 2.5e-3 (explicit) and 4.0e-3 (implicit, the first order time error of 100
# backward Euler steps).
RUNS = [
    ("resistive_heating_explicit", [], 5.0e-3),
    ("resistive_heating_implicit", ["--implicit", "--fixed_fluid"], 8.0e-3),
    ("resistive_heating_explicit_mixed", ["--mixed"], 5.0e-3),
    (
        "resistive_heating_implicit_mixed",
        ["--implicit", "--fixed_fluid", "--mixed"],
        8.0e-3,
    ),
    (
        "resistive_heating_spitzer",
        [
            "--implicit",
            "--fixed_fluid",
            "--mixed",
            "spitzer",
            "--rho",
            "2",
            "--b0",
            "1e7",
            "--b1",
            str(SPITZER_B1),
            "--eta",
            str(SPITZER_ETA),
            "--tlim",
            "2.5e-7",
        ],
        8.0e-3,
    ),
]


# Run riot
def run(**kwargs):
    for problem_id, args, _ in RUNS:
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
    for problem_id, args, max_err in RUNS:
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
        spitzer = "spitzer" in args
        eta, b1 = (SPITZER_ETA, SPITZER_B1) if spitzer else (ETA, B1)
        heating = ohmic_heating(x, data.Time, eta, b1)
        err = np.abs(u1 - u0 - heating).max() / heating.max()
        if not err <= max_err:
            logger.warning(
                "{0}: heating error {1:g} > {2:g}".format(problem_id, err, max_err)
            )
            analyze_status = False
        if "--mixed" in args:
            # Both Coulomb logs sit at the Lee-Moore floor. At common Te,
            # sigma is proportional to 1/Z, with Z = (1, 4).
            shares = (4.0 / 7.0, 3.0 / 7.0) if spitzer else (0.25, 0.75)
            for m, share in enumerate(shares):
                field = f"c.c.mat.total_material_energy_{m}"
                _, em0 = along_x(data0, field)
                _, em1 = along_x(data, field)
                residual = em1 - em0 - share * (u1 - u0)
                share_err = np.abs(residual).max() / heating.max()
                share_tol = 1.0e-8 if "--fixed_fluid" in args else max_err
                if not share_err <= share_tol:
                    logger.warning(
                        f"{problem_id}: material {m} heating error {share_err:g}"
                    )
                    analyze_status = False
        if spitzer:
            _, ue0 = along_x(data0, "c.c.bulk.electron_internal_energy")
            _, ue1 = along_x(data, "c.c.bulk.electron_internal_energy")
            _, diffusivity = along_x(data, "c.c.bulk.Deta")
            if not (np.array_equal(ue0, ue1) and np.allclose(diffusivity, eta)):
                logger.warning(
                    f"{problem_id}: electron energy or capped diffusivity changed"
                )
                analyze_status = False
        # Uniform cells, so the total energy is the mean over the cells
        de = abs(e1.mean() - e0.mean()) / heating.max()
        if not de <= 1.0e-10:
            logger.warning("{0}: total energy changed by {1:g}".format(problem_id, de))
            analyze_status = False
    return analyze_status
