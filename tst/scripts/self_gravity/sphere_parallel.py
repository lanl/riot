# ========================================================================================
# (C) (or copyright) 2026. Triad National Security, LLC. All rights reserved.
#
# This program was produced under U.S. Government contract 89233218CNA000001 for Los
# Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
# for the U.S. Department of Energy/National Nuclear Security Administration. All rights
# in the program are reserved by Triad National Security, LLC, and the U.S. Department
# of Energy/National Nuclear Security Administration. The Government is granted for
# itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
# license in this material to reproduce, prepare derivative works, distribute copies to
# the public, perform publicly and display publicly, and to permit others to do so.
# ========================================================================================
# This file was made in part with generative AI.
# Self-gravity: the sphere on 2 ranks with one block per partition must reproduce the
# serial phi to round-off, and after one step from rest at uniform pressure the momentum
# change must be the gravity source -dt rho grad(phi)

import logging
import numpy as np
import scripts.utils.riot as riot
import scripts.self_gravity as sg
from phdf import phdf

logger = logging.getLogger("riot" + __name__[7:])  # set logger name

res = 32
meshblock = 16  # 8 blocks, so pack_size = 1 gives several partitions per rank
phi_rtol = 1.0e-12
mom_rtol = 1.0e-2
outvars = "parthenon/output1/variables=c.c.bulk.rho,c.c.bulk.momentum,grav.phi"

cases = {
    "sg_parallel_serial": (1, []),
    "sg_parallel_mpi": (2, ["parthenon/mesh/pack_size=1"]),
}


def run(**kwargs):
    logger.debug("Generating input " + __name__)
    riot.generate(sg.input_script)
    logger.debug("Running test " + __name__)
    for job_id, (nproc, extra) in cases.items():
        sg.run_sphere(job_id, res, meshblock, [outvars] + extra, nproc)


def analyze():
    logger.debug("Analyzing test " + __name__)
    serial, mpi = (
        phdf("{:s}/{:s}.out1.final.phdf".format(sg.run_dir, job_id)) for job_id in cases
    )
    zz, yy, xx = serial.GetVolumeLocations(flatten=False)
    phi = serial.Get("grav.phi", flatten=False).reshape(xx.shape)
    phi_mpi = mpi.Get("grav.phi", flatten=False).reshape(xx.shape)

    analyze_status = True
    phi_err = np.abs(phi_mpi - phi).max() / np.abs(phi).max()
    logger.info("phi, 2 ranks vs serial: max rel. difference {:.3e}".format(phi_err))
    if not phi_err < phi_rtol:
        logger.warning(
            "phi differs between 2 ranks and serial above {:g}".format(phi_rtol)
        )
        analyze_status = False

    # x momentum against -dt rho dphi/dx, by central differences inside each block
    rho = serial.Get("c.c.bulk.rho", flatten=False).reshape(xx.shape)
    mom = serial.Get("c.c.bulk.momentum", flatten=False)
    mom_x = mom.reshape((xx.shape[0], 3) + xx.shape[1:])[:, 0, ..., 1:-1]
    expected = (
        -serial.Time
        * rho[..., 1:-1]
        * (phi[..., 2:] - phi[..., :-2])
        / (xx[..., 2:] - xx[..., :-2])
    )
    inside = rho[..., 1:-1] > 0.1 * sg.rho0
    mom_err = np.linalg.norm(mom_x[inside] - expected[inside]) / np.linalg.norm(
        expected[inside]
    )
    logger.info("momentum vs -dt rho grad(phi): rel. L2 error {:.3e}".format(mom_err))
    if not mom_err < mom_rtol:
        logger.warning("momentum source error above {:g}".format(mom_rtol))
        analyze_status = False
    return analyze_status
