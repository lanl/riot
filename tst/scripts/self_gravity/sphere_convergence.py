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
# Self-gravity: monopole potential of a centered sphere at 16^3, 32^3, 64^3; the L2
# errors of phi and g_x must decrease with resolution

import logging
import scripts.utils.riot as riot
import scripts.self_gravity as sg

logger = logging.getLogger("riot" + __name__[7:])  # set logger name

resolutions = [16, 32, 64]
meshblock = 16


def job_id(res):
    return "sg_sphere_{:d}".format(res)


def run(**kwargs):
    logger.debug("Generating input " + __name__)
    riot.generate(sg.input_script)
    logger.debug("Running test " + __name__)
    for res in resolutions:
        sg.run_sphere(job_id(res), res, min(meshblock, res))


def analyze():
    logger.debug("Analyzing test " + __name__)
    errs = [sg.l2_errors(job_id(res)) for res in resolutions]
    for res, (ephi, egx) in zip(resolutions, errs):
        logger.info(
            "{:d}^3: phi L2 = {:.3e}, g_x L2 = {:.3e}".format(res, ephi, egx)
        )

    analyze_status = True
    for (res0, e0), (res1, e1) in zip(
        zip(resolutions, errs), zip(resolutions[1:], errs[1:])
    ):
        for name, a, b in [("phi", e0[0], e1[0]), ("g_x", e0[1], e1[1])]:
            if not b < a:
                logger.warning(
                    "{:s} L2 error does not decrease from {:d}^3 to {:d}^3: "
                    "{:.3e} -> {:.3e}".format(name, res0, res1, a, b)
                )
                analyze_status = False
    return analyze_status
