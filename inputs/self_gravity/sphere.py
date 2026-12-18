#!/usr/bin/env python3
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
# Static polytrope-like sphere rho = rho0 (1 - r^2/r0^2)^2 for r < r0 in a near-vacuum
# background, for checking the self-gravity potential against the analytic solution.
# Units with G = 1 (four_pi_G = 4 pi). The sphere center is set in <sphere/params>.

import numpy as np
import riot


def make_input():
    riot.input("riot", problem="region_pgen")

    riot.input("parthenon/job", problem_id="sphere")

    riot.input(
        "parthenon/output1",
        variables=["c.c.bulk.rho", "grav.phi"],
        file_type="hdf5",
        dt=1.0,
    )

    # One step: phi is only computed inside a step, so a t = 0 output has phi = 0
    riot.input("parthenon/time", nlim=1, tlim=1.0, integrator="rk2", ncycle_out=1)

    riot.input(
        "parthenon/mesh",
        nx1=32,
        x1min=-0.5,
        x1max=0.5,
        ix1_bc="outflow",
        ox1_bc="outflow",
        nx2=32,
        x2min=-0.5,
        x2max=0.5,
        ix2_bc="outflow",
        ox2_bc="outflow",
        nx3=32,
        x3min=-0.5,
        x3max=0.5,
        ix3_bc="outflow",
        ox3_bc="outflow",
    )

    riot.input("parthenon/meshblock", nx1=16, nx2=16, nx3=16)

    riot.input("material0", eos_type="IdealGas", Gamma=5.0 / 3.0, Cv=1.0)

    riot.input("physics", hydro=True, self_gravity=True)

    riot.input(
        "self_gravity",
        units_override=True,
        four_pi_G=4.0 * np.pi,
        type="multipole",
        lmax=0,
        center="com",
    )

    riot.input(
        "region0",
        name="sphere",
        mask_type="background",
        matid=0,
        c_m_pressure=1.0,
        c_c_bulk_velocity=[0.0, 0.0, 0.0],
    )

    riot.input(
        "sphere/params", rho0=1.0, r0=0.25, xc=0.0, yc=0.0, zc=0.0, rho_bg=1.0e-8
    )


class sphere:
    def __init__(self):
        pass

    def c_m_rho(self, pos, rho):
        r2 = (
            (pos[:, self.x] - self.xc) ** 2
            + (pos[:, self.y] - self.yc) ** 2
            + (pos[:, self.z] - self.zc) ** 2
        )
        profile = np.maximum(1.0 - r2 / self.r0**2, 0.0) ** 2
        rho[:] = self.rho0 * profile + self.rho_bg


if __name__ == "__main__":
    make_input()
    riot.input.generate_input()
