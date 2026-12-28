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

# A ray that has been through laser/max_ray_passes passes is removed, so that a ray that
# cannot get out of a corner case of the transport cannot hold up a sweep. The input is
# that of laser_head_on_interface, whose ray reaches the block boundary at x = 0.5, the
# interface, at the end of its first pass and would cross it in its second. With a limit
# of one pass it is removed there, and no energy gets beyond the interface.

import logging

import h5py
import numpy as np

import scripts.utils.riot as riot

logger = logging.getLogger("riot" + __name__[7:])
nranks = 2
problem_id = "laser_ray_pass_limit"
input_id = "laser_head_on_interface"

interface = 0.5


def run(**kwargs):
    riot.generate(input_id + ".py")
    riot.mpirun(
        nranks,
        input_id + ".rin",
        [
            f"parthenon/job/problem_id={problem_id}",
            "laser/max_ray_passes=1",
        ],
    )


def analyze():
    passed = True

    passes = 0.0
    with open(f"build/src/{problem_id}.out0.hst") as hst:
        for line in hst:
            if line.startswith("#"):
                continue
            passes = max(passes, float(line.split()[4]))
    if passes > 2:
        logger.warning("The laser sweep needed %d passes, at most 2 expected", passes)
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
        logger.warning(
            "The ray deposited no laser energy density before it was removed"
        )
        passed = False
    if beyond != 0.0:
        logger.warning(
            "The ray went on past its pass limit: laser energy density %g beyond the "
            "interface",
            beyond,
        )
        passed = False

    return passed
