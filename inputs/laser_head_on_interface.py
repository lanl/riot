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

# One laser ray, along x, crosses the face between a ballistic region (x < 0.5, electron
# temperature below the refraction cutoff) and a refracting one (x > 0.5) at normal
# incidence. The density rises along y, and only a little along x, so the density
# gradient, which gives the optical normal at the face, is nearly tangent to the face. The
# density just past the face is slightly higher than the ray's own, so refracting about
# the optical normal gives a reflection. Crossed head on, the ray can go through the face,
# and it must.

import numpy as np
import riot

# the faces of the cells are at multiples of 1/32, and the interface is at a block face
INTERFACE = 0.5
# the middle of a cell, so the ray does not run along a cell face
RAY_Y = 0.265625
CUTOFF = 1.0e8
T_BALLISTIC = 5.0e7
T_REFRACTING = 2.0e8
BASE_DENSITY = 0.5  # in units of the critical density, at the ray
SLOPE = 1.0  # of the density in y, in units of the critical density per unit length
STEP = 0.0015  # increase of the density across the interface


def make_input():
    riot.input("riot", problem="region_pgen")
    riot.input("parthenon/job", problem_id="laser_head_on_interface")
    riot.input("parthenon/output0", file_type="hst", dt=1.0e-14)
    riot.input(
        "parthenon/output1",
        variables=["c.c.bulk.laser_energy_density"],
        file_type="hdf5",
        dt=1.0,
        sparse_seed_nans=True,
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
        refinement="none",
        nghost=2,
        nx1=32,
        x1min=0.0,
        x1max=1.0,
        ix1_bc="outflow",
        ox1_bc="outflow",
        nx2=16,
        x2min=0.0,
        x2max=0.5,
        ix2_bc="outflow",
        ox2_bc="outflow",
        nx3=1,
        x3min=-0.5,
        x3max=0.5,
        ix3_bc="periodic",
        ox3_bc="periodic",
    )
    riot.input("parthenon/meshblock", nx1=16, nx2=16, nx3=1)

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
        name="head_on_interface",
        mask_type="background",
        matid=0,
        file=__file__,
    )
    riot.input("physics", hydro=True, fixed_fluid=True, lasers=True, ionization=True)
    riot.input("hydro", recon="plm", cfl=0.8)
    riot.input("ionization", fully_ionized=True)
    riot.input(
        "laser",
        enable_deposition=True,
        refraction_temperature_cutoff=CUTOFF,
    )
    riot.input(
        "laser0",
        lens_x=[0.0, RAY_Y, 0.0],
        target_x=[1.0, RAY_Y, 0.0],
        target_size_ratio=1.0e-9,
        phi=0.0,
        phi_axis="z",
        power_semi_major_axis=1.0e-12,
        power_semi_minor_axis=1.0e-12,
        distribution="flat",
        grid_type="equal_area",
        nr=1,
        ntarget=1,
        time_ns=[0.0, 1.0],
        power_watts=[1.0, 1.0],
    )


constants = riot.constants()
NCRIT = np.pi * constants.me * constants.c**2 / ((351.0e-7) ** 2 * constants.qe**2)


class head_on_interface:
    def __init__(self):
        pass

    def _beyond(self, pos):
        return pos[:, self.x] > INTERFACE

    def c_m_rho(self, pos, rho):
        density = BASE_DENSITY + SLOPE * (pos[:, self.y] - RAY_Y)
        density = density + STEP * self._beyond(pos)
        rho[:] = NCRIT * density * constants.amu

    def c_m_pressure(self, pos, press):
        density = BASE_DENSITY + SLOPE * (pos[:, self.y] - RAY_Y)
        density = density + STEP * self._beyond(pos)
        temperature = np.where(self._beyond(pos), T_REFRACTING, T_BALLISTIC)
        press[:] = (2.0 / 3.0) * NCRIT * density * constants.amu * 3.0e7 * temperature


if __name__ == "__main__":
    make_input()
    riot.input.generate_input()
