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
# Self-gravity: sphere offset from the origin. Expanding about the center of mass must
# match the centered sphere; expanding about the origin must be clearly worse

import logging
import scripts.utils.riot as riot
import scripts.self_gravity as sg

logger = logging.getLogger("riot" + __name__[7:])  # set logger name

res = 32
meshblock = 16
offset = (0.05, 0.02, -0.03)
match_factor = 1.5  # com error at most this times the centered error
worse_factor = 2.0  # origin error at least this times the com error

cases = {
    "sg_offset_centered": ((0.0, 0.0, 0.0), "com"),
    "sg_offset_com": (offset, "com"),
    "sg_offset_origin": (offset, "origin"),
}


def run(**kwargs):
    logger.debug("Generating input " + __name__)
    riot.generate(sg.input_script)
    logger.debug("Running test " + __name__)
    for job_id, (center, mode) in cases.items():
        extra = [
            "self_gravity/center=" + mode,
            "sphere/params/xc=" + repr(center[0]),
            "sphere/params/yc=" + repr(center[1]),
            "sphere/params/zc=" + repr(center[2]),
        ]
        sg.run_sphere(job_id, res, meshblock, extra)


def analyze():
    logger.debug("Analyzing test " + __name__)
    errs = {}
    for job_id, (center, mode) in cases.items():
        errs[job_id] = sg.l2_errors(job_id, center)
        logger.info(
            "{:s}: phi L2 = {:.3e}, g_x L2 = {:.3e}".format(job_id, *errs[job_id])
        )

    analyze_status = True
    for q, name in enumerate(["phi", "g_x"]):
        centered = errs["sg_offset_centered"][q]
        com = errs["sg_offset_com"][q]
        origin = errs["sg_offset_origin"][q]
        if com > match_factor * centered:
            logger.warning(
                "{:s}: com run error {:.3e} above {:g} x centered {:.3e}".format(
                    name, com, match_factor, centered
                )
            )
            analyze_status = False
        if origin < worse_factor * com:
            logger.warning(
                "{:s}: origin run error {:.3e} below {:g} x com {:.3e}".format(
                    name, origin, worse_factor, com
                )
            )
            analyze_status = False
    return analyze_status
