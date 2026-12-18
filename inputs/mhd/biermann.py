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
#
# The Biermann battery of the generalized Ohm's law, the EMF -chi k_B T_e grad ln n_e in
# the B solve. The plasma is fully ionized hydrogen in CGS units on the periodic unit
# square, held at rest without the electron-ion coupling, at B = 0, with the density
# rho (1 + --amp f(x, y)) and the electron temperature T (1 + --amp g(x, y)), where
# --case sets f and g:
#   cross:      f = sin(2 pi y), g = sin(2 pi x). The crossed gradients generate B_z at
#               the rate chi k_B grad T_e x grad ln n_e.
#   affine:     f = sin(2 pi x) + cos(2 pi y), and T_e affine in ln n_e, g = ln(1 + amp
#               f) / amp, so no field is generated.
#   uniform_te: f as in affine and g = 0, so no field is generated.
# --eta is the (constant) magnetic diffusivity, small, so the field does not diffuse.

import argparse
import numpy as np

CASES = ["cross", "affine", "uniform_te"]


def density_shape(case, x, y):
    if case == "cross":
        return np.sin(2.0 * np.pi * y)
    return np.sin(2.0 * np.pi * x) + np.cos(2.0 * np.pi * y)


def temperature_shape(case, amp, x, y):
    if case == "cross":
        return np.sin(2.0 * np.pi * x)
    if case == "affine":
        return np.log(1.0 + amp * density_shape(case, x, y)) / amp
    return 0.0 * x


def make_input():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, default="cross")
    parser.add_argument("--nx", type=int, default=32, help="Cells along x and y")
    parser.add_argument("--nblock", type=int, default=16, help="Meshblock size")
    parser.add_argument("--rho", type=float, default=1.0e-3, help="Gas density")
    parser.add_argument("--temp", type=float, default=1.0e7, help="Temperature (K)")
    parser.add_argument("--amp", type=float, default=0.1, help="Mode amplitude")
    parser.add_argument("--eta", type=float, default=1.0e-6, help="Diffusivity")
    parser.add_argument("--tlim", type=float, default=1.0e-9, help="Final time")
    parser.add_argument("--nsteps", type=int, default=10, help="Number of steps")
    args = parser.parse_args()

    riot.input("riot", problem="region_pgen")
    riot.input("parthenon/job", problem_id="biermann")
    riot.input("parthenon/output0", file_type="hst", dt=-1, dn=1)
    riot.input(
        "parthenon/output1",
        variables=[
            "c.c.bulk.bfield",
            "c.c.bulk.electron_temperature",
            "c.c.bulk.electron_number_density",
            "c.c.bulk.electron_internal_energy",
            "c.c.bulk.internal_energy",
            "c.c.bulk.total_material_energy",
        ],
        file_type="hdf5",
        dt=2.0 * args.tlim,
    )
    riot.input(
        "parthenon/time",
        # nlim, since round-off in tlim / nsteps could add a sliver of a step
        nlim=args.nsteps,
        tlim=2.0 * args.tlim,
        integrator="rk2",
        ncycle_out=100,
        dt_force=args.tlim / args.nsteps,
    )

    mesh = dict(nghost=4, multigrid=True)
    for d, n in enumerate([args.nx, args.nx, 1]):
        x = "x" + str(d + 1)
        mesh["n" + x] = n
        mesh[x + "min"] = 0.0
        mesh[x + "max"] = 1.0 if d < 2 else 1.0 / args.nx
        mesh["i" + x + "_bc"] = "periodic"
        mesh["o" + x + "_bc"] = "periodic"
    riot.input("parthenon/mesh", **mesh)
    riot.input("parthenon/meshblock", nx1=args.nblock, nx2=args.nblock, nx3=1)

    # 3/2 (Z + 1) k_B N_A / A of hydrogen
    const = riot.constants()
    eos = dict(eos_type="IdealGas", Gamma=5.0 / 3.0, Cv=3.0 * const.kb * const.na)
    riot.input("material0", eos="plasma", electron_eos="plasma")
    riot.input(
        "plasma", zsplit=True, mean_atomic_mass=1.0, mean_atomic_number=1.0, **eos
    )
    riot.input(
        "ionization",
        fully_ionized=True,
        root_tol=1.0e-20,
        electron_ion_coupling=False,
    )

    riot.input(
        "physics",
        hydro=True,
        mhd=True,
        generalized_ohm=True,
        ionization=True,
        fixed_fluid=True,
    )
    riot.input("hydro", recon="plm", cfl=0.4)
    riot.input(
        "generalized_ohm",
        mode="implicit",
        model="constant",
        eta=args.eta,
        biermann=True,
    )
    riot.input("generalized_ohm/solver_params", residual_tolerance=1.0e-12)

    riot.input("regions", file=__file__, name="biermann")
    riot.input(
        "region0",
        name="biermann",
        mask_type="background",
        matid=0,
        file=__file__,
    )
    riot.input(
        "biermann/params", case=args.case, rho=args.rho, temp=args.temp, amp=args.amp
    )


class biermann:
    def c_m_rho_0(self, pos, rho):
        f = density_shape(self.case, pos[:, self.x], pos[:, self.y])
        rho[:] = self.rho * (1.0 + self.amp * f)

    def c_m_temperature_0(self, pos, temp):
        temp[:] = self.temp

    def c_c_bulk_electron_temperature(self, pos, temp):
        g = temperature_shape(self.case, self.amp, pos[:, self.x], pos[:, self.y])
        temp[:] = self.temp * (1.0 + self.amp * g)

    def c_c_bulk_velocity(self, pos, vel):
        vel[:] = 0.0

    def f_b_bfield(self, pos, b):
        b[:] = 0.0


if __name__ == "__main__":
    # Imported here so the regression test can import the shapes above without loading
    # singularity_eos
    import riot

    make_input()
    riot.input.generate_input()
