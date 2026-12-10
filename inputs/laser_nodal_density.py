#!/usr/bin/env python3
# ========================================================================================
# (C) (or copyright) 2026-2026. Triad National Security, LLC. All rights reserved.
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

import numpy as np
import riot


def make_input():
    riot.input("riot", problem="region_pgen")
    riot.input("parthenon/job", problem_id="laser_nodal_density")
    riot.input(
        "parthenon/output1",
        variables=["n.electron_number_density"],
        file_type="hdf5",
        dt=1.0,
    )
    riot.input(
        "parthenon/time",
        nlim=1,
        tlim=1.0e-13,
        dt_init=1.0e-13,
        integrator="rk2",
        ncycle_out=1,
    )
    riot.input(
        "parthenon/mesh",
        refinement="static",
        nghost=2,
        nx1=16,
        x1min=0.0,
        x1max=1.0,
        ix1_bc="outflow",
        ox1_bc="outflow",
        nx2=16,
        x2min=0.0,
        x2max=1.0,
        ix2_bc="outflow",
        ox2_bc="outflow",
        nx3=1,
        x3min=-0.5,
        x3max=0.5,
        ix3_bc="periodic",
        ox3_bc="periodic",
    )
    riot.input("parthenon/meshblock", nx1=8, nx2=8, nx3=1)
    riot.input(
        "parthenon/static_refinement0",
        x1min=0.0,
        x1max=0.5,
        x2min=0.0,
        x2max=0.5,
        x3min=-0.5,
        x3max=0.5,
        level=1,
    )

    riot.input("materials", sparse_dealloc=True)
    riot.input(
        "material0",
        eos="ideal_eos",
        electron_eos="ideal_eos",
        max_bnd_level=0,
        max_mat_level=0,
    )
    riot.input(
        "ideal_eos",
        eos_type="IdealGas",
        Gamma=5.0 / 3.0,
        Cv=3.0e7,
        mean_atomic_number=1.0,
        mean_atomic_mass=1.0,
        zsplit=True,
    )
    riot.input(
        "region0",
        name="smooth_density",
        mask_type="background",
        matid=0,
        c_m_pressure=1.0e6,
    )

    riot.input(
        "physics",
        hydro=True,
        fixed_fluid=True,
        lasers=True,
        ionization=True,
    )
    riot.input("hydro", recon="plm", cfl=0.8)
    riot.input("ionization", fully_ionized=True)
    riot.input(
        "laser",
        enable_deposition=False,
        node_interp_order=2,
        refraction_temperature_cutoff=0.0,
    )
    riot.input(
        "laser0",
        lens_x=[0.0, 0.25, 0.0],
        target_x=[1.0, 0.25, 0.0],
        target_size_ratio=1.0,
        phi=0.0,
        phi_axis="z",
        power_semi_major_axis=1.0e-6,
        power_semi_minor_axis=1.0e-6,
        distribution="flat",
        grid_type="equal_area",
        nr=1,
        ntarget=8,
        time_ns=[0.0, 1.0],
        power_watts=[1.0, 1.0],
    )


constants = riot.constants()


class smooth_density:
    def __init__(self):
        pass

    def c_m_rho(self, pos, rho):
        wavelength = 351.0e-7
        ncrit = (
            np.pi
            * constants.me
            * constants.c**2
            / (wavelength**2 * constants.qe**2)
            np.pi * constants.me * constants.c**2 / (wavelength**2 * constants.qe**2)
        )
        number_density = ncrit * (
            0.2 + 0.1 * pos[:, self.x] + 0.2 * pos[:, self.y] ** 2
        )
        rho[:] = number_density * constants.amu


if __name__ == "__main__":
    make_input()
    riot.input.generate_input()
