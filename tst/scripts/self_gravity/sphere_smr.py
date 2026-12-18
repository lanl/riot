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
# Self-gravity: centered sphere on a 16^3 base grid with two SMR levels covering it

import logging
import scripts.utils.riot as riot
import scripts.self_gravity as sg

logger = logging.getLogger("riot" + __name__[7:])  # set logger name

job_id = "sg_sphere_smr"
res = 16
meshblock = 8
phi_l2_limit = 5.0e-3
gx_l2_limit = 5.0e-2

smr = [
    "parthenon/mesh/refinement=static",
    "parthenon/static_refinement0/x1min=-0.25",
    "parthenon/static_refinement0/x1max=0.25",
    "parthenon/static_refinement0/x2min=-0.25",
    "parthenon/static_refinement0/x2max=0.25",
    "parthenon/static_refinement0/x3min=-0.25",
    "parthenon/static_refinement0/x3max=0.25",
    "parthenon/static_refinement0/level=2",
]


def run(**kwargs):
    logger.debug("Generating input " + __name__)
    riot.generate(sg.input_script)
    logger.debug("Running test " + __name__)
    sg.run_sphere(job_id, res, meshblock, smr)


def analyze():
    logger.debug("Analyzing test " + __name__)
    ephi, egx = sg.l2_errors(job_id)
    logger.info("SMR: phi L2 = {:.3e}, g_x L2 = {:.3e}".format(ephi, egx))

    analyze_status = True
    if ephi > phi_l2_limit:
        logger.warning(
            "SMR phi L2 error {:.3e} above {:.3e}".format(ephi, phi_l2_limit)
        )
        analyze_status = False
    if egx > gx_l2_limit:
        logger.warning("SMR g_x L2 error {:.3e} above {:.3e}".format(egx, gx_l2_limit))
        analyze_status = False
    return analyze_status
