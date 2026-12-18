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
# Self-gravity: centered sphere on 16^3 and 32^3 base grids, each with two SMR levels on
# [-0.25, 0.25]^3. The radial bins follow the base grid as in sphere_convergence, so
# both tests compare at equal bin counts. The L2 errors must decrease with resolution,
# and the 16^3 run must stay within fixed limits

import logging
import scripts.utils.riot as riot
import scripts.self_gravity as sg

logger = logging.getLogger("riot" + __name__[7:])  # set logger name

resolutions = [16, 32]  # base grid
nlevel = 2  # SMR levels above the base grid
meshblock = 8
limit_res = 16  # the run checked against the fixed limits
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
    "parthenon/static_refinement0/level=" + repr(nlevel),
]


def job_id(res):
    return "sg_sphere_smr_{:d}".format(res)


def finest(res):
    """Cells per dimension on the finest level."""
    return res * 2**nlevel


def run(**kwargs):
    logger.debug("Generating input " + __name__)
    riot.generate(sg.input_script)
    logger.debug("Running test " + __name__)
    for res in resolutions:
        sg.run_sphere(job_id(res), res, meshblock, smr)


def analyze():
    logger.debug("Analyzing test " + __name__)
    errs = [sg.l2_errors(job_id(res)) for res in resolutions]
    for res, (ephi, egx) in zip(resolutions, errs):
        logger.info(
            "SMR {:d}^3 (finest {:d}^3): phi L2 = {:.3e}, g_x L2 = {:.3e}".format(
                res, finest(res), ephi, egx
            )
        )

    analyze_status = True
    for (res0, e0), (res1, e1) in zip(
        zip(resolutions, errs), zip(resolutions[1:], errs[1:])
    ):
        for name, a, b in [("phi", e0[0], e1[0]), ("g_x", e0[1], e1[1])]:
            if not b < a:
                logger.warning(
                    "SMR {:s} L2 error does not decrease from {:d}^3 to {:d}^3: "
                    "{:.3e} -> {:.3e}".format(name, res0, res1, a, b)
                )
                analyze_status = False

    ephi, egx = errs[resolutions.index(limit_res)]
    if ephi > phi_l2_limit:
        logger.warning(
            "SMR {:d}^3 phi L2 error {:.3e} above {:.3e}".format(
                limit_res, ephi, phi_l2_limit
            )
        )
        analyze_status = False
    if egx > gx_l2_limit:
        logger.warning(
            "SMR {:d}^3 g_x L2 error {:.3e} above {:.3e}".format(
                limit_res, egx, gx_l2_limit
            )
        )
        analyze_status = False
    return analyze_status
