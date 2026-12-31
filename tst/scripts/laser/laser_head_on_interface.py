# ========================================================================================
#  (C) (or copyright) 2026-2026. Triad National Security, LLC. All rights reserved.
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

# A ray crosses, at normal incidence, the face between a ballistic and a refracting
# region where the density gradient is nearly tangent to the face (see
# inputs/laser_head_on_interface.py). The ray used to be reflected there. Had it been
# reflected at both faces of a channel, it would have bounced between them until
# absorbed, and the laser sweep would have needed up to its limit of 100000 passes.

import logging

import h5py
import numpy as np

import scripts.utils.riot as riot

logger = logging.getLogger("riot" + __name__[7:])
nranks = 2
problem_id = "laser_head_on_interface"
input_id = "laser_head_on_interface"

interface = 0.5
# a healthy sweep takes a few passes; a ray that is stuck takes thousands
max_passes = 10


def run(**kwargs):
    riot.generate(input_id + ".py")
    riot.mpirun(nranks, input_id + ".rin", [])


def analyze():
    passed = True

    passes = 0.0
    with open(f"build/src/{problem_id}.out0.hst") as hst:
        for line in hst:
            if line.startswith("#"):
                continue
            passes = max(passes, float(line.split()[4]))
    if passes > max_passes:
        logger.warning(
            "The laser sweep needed %d passes, at most %d expected", passes, max_passes
        )
        passed = False

    with h5py.File(f"build/src/{problem_id}.out1.final.phdf", "r") as data:
        energy_density = np.nan_to_num(data["c.c.bulk.laser_energy_density"][:])
        x = data["Locations/x"][:]
    total = 0.0
    beyond = 0.0
    for block in range(energy_density.shape[0]):
        xc = 0.5 * (x[block][1:] + x[block][:-1])
        per_column = energy_density[block, 0].sum(axis=0)
        total += per_column.sum()
        beyond += per_column[xc > interface].sum()
    if not total > 0.0:
        logger.warning("The ray deposited no laser energy density at all")
        return False
    # the ray goes on into the refracting region, where most of its path is
    if beyond < 1.0e-3 * total:
        logger.warning(
            "The ray did not cross the interface: the fraction of the laser energy "
            "density beyond it is %g",
            beyond / total,
        )
        passed = False

    return passed
