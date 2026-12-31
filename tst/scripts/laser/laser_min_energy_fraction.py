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

# A ray whose energy has fallen below laser/min_energy_fraction of its initial energy is
# removed, so that a ray that is absorbed ever more weakly while it is trapped does not
# have to be traced until its energy underflows. The input is that of
# laser_head_on_interface, whose ray has 2% of its energy left when it reaches the
# interface at x = 0.5. With a fraction of 10% the ray is removed before it gets there,
# and no energy gets beyond the interface.

import logging

import h5py
import numpy as np

import scripts.utils.riot as riot

logger = logging.getLogger("riot" + __name__[7:])
nranks = 2
problem_id = "laser_min_energy_fraction"
input_id = "laser_head_on_interface"

interface = 0.5


def run(**kwargs):
    riot.generate(input_id + ".py")
    riot.mpirun(
        nranks,
        input_id + ".rin",
        [
            f"parthenon/job/problem_id={problem_id}",
            "laser/min_energy_fraction=0.1",
        ],
    )


def analyze():
    passed = True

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
            "The ray was not removed when its energy fell below the limit: laser energy "
            "density %g beyond the interface",
            beyond,
        )
        passed = False

    return passed
