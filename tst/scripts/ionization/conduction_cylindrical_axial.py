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

import logging
import os

import numpy as np
from phdf import phdf
import scripts.utils.riot as riot

file_id = "ionization/conduction_cylindrical_axial"
problem_id = "conduction_cylindrical_axial"
logger = logging.getLogger("riot" + __name__[7:])


def run(**kwargs):
    logger.debug("Generating input " + __name__)
    riot.generate(file_id + ".py")
    error_file = "build/src/" + problem_id + "-errs.dat"
    if os.path.exists(error_file):
        os.remove(error_file)
    riot.mpirun(4, file_id + ".rin", [])


def analyze():
    data = phdf("build/src/" + problem_id + ".out1.final.phdf")
    if data.Coordinates != "UniformCylindrical":
        logger.warning("Skipping " + __name__ + " in a " + data.Coordinates + " build")
        return True

    temperature = np.squeeze(
        data.Get("c.c.bulk.electron_temperature", flatten=False)
    )
    samples = {}
    for block, z_faces in enumerate(data.yf):
        z_centers = 0.5 * (z_faces[1:] + z_faces[:-1])
        for j, z in enumerate(z_centers):
            samples.setdefault(round(float(z), 14), []).extend(
                np.ravel(temperature[block, j, :])
            )
    radial_error = max(np.max(values) - np.min(values) for values in samples.values())

    te_l1, electron_error, total_error = np.loadtxt(
        "build/src/" + problem_id + "-errs.dat",
        usecols=[4, 5, 6],
        ndmin=2,
    )[-1]
    analyze_status = True
    if not np.isfinite(te_l1) or te_l1 > 1.0e-4:
        logger.warning(f"axial cylindrical conduction L1 error = {te_l1:.15e}")
        analyze_status = False
    if not np.isfinite(radial_error) or radial_error > 1.0e-12:
        logger.warning(f"spurious radial temperature variation = {radial_error:.15e}")
        analyze_status = False
    energy_errors = np.array([electron_error, total_error])
    if not np.all(np.isfinite(energy_errors)) or np.max(energy_errors) > 1.0e-12:
        logger.warning(
            "cylindrical axial conduction failed energy conservation: "
            f"electron={electron_error:.15e}, total={total_error:.15e}"
        )
        analyze_status = False
    return analyze_status
