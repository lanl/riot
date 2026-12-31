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

# Regression test: electron conduction of an axial Fourier mode in r-z cylindrical
# coordinates on a mesh with a statically refined region. The temperature must stay
# independent of r, decay as the analytic solution, and conserve energy. Only meaningful
# in a -DPARTHENON_COORDINATES=UniformCylindrical build; it passes trivially otherwise.

import logging

import numpy as np
from phdf import phdf

import scripts.utils.conduction as conduction

file_id = "ionization/conduction_cylindrical_axial"
problem_id = "conduction_cylindrical_axial"
logger = logging.getLogger("riot" + __name__[7:])

# Error relative to the analytic change T(t) - T(0); see conduction_analytic.py.
relative_tolerance = 0.05


def run(**kwargs):
    logger.debug("Runnning test " + __name__)
    conduction.run(file_id, problem_id, 4)


def analyze():
    logger.debug("Analyzing test " + __name__)
    data = phdf("build/src/" + problem_id + ".out1.final.phdf")
    if data.Coordinates != "UniformCylindrical":
        logger.warning("Skipping " + __name__ + " in a " + data.Coordinates + " build")
        return True

    # spread of the temperature over r at each z
    temperature = np.squeeze(data.Get("c.c.bulk.electron_temperature", flatten=False))
    samples = {}
    for block, z_faces in enumerate(data.yf):
        z_centers = 0.5 * (z_faces[1:] + z_faces[:-1])
        for j, z in enumerate(z_centers):
            samples.setdefault(round(float(z), 14), []).extend(
                np.ravel(temperature[block, j, :])
            )
    radial_spread = max(np.max(values) - np.min(values) for values in samples.values())

    errors = conduction.last_errors(problem_id)
    axial = conduction.within(
        logger, "spurious radial variation", radial_spread, 1.0e-12
    )
    accurate = conduction.check_decay(logger, errors, relative_tolerance)
    conserved = conduction.check_energy(logger, errors)
    return axial and accurate and conserved
