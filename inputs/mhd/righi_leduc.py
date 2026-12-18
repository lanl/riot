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
# The Righi-Leduc effect of the generalized Ohm's law, the cross-field heat flux
# -kappa_wedge bhat x grad T_e of the braginskii conductivity of the electron conduction.
# The plasma is fully ionized hydrogen in CGS units (density --rho) on the periodic unit
# square, held at rest without the electron-ion coupling, in the field
#   B = B0 (1 + --delta sin(2 pi x)) z
# (Riot units, B_gauss / sqrt(4 pi)) at the temperature
#   T = --temp (1 + --epsilon sin(2 pi y)).
# The flux carries heat along y at the rate d_x kappa_wedge, so the temperature mode
# moves along y, at a speed that varies with x. --no_righi_leduc leaves the flux out, the
# control of the regression test. --eta scales the magnetic diffusivity. With --nsteps 0
# the timestep is that of the package rather than forced.

import argparse
import numpy as np


def field(b0, delta, x):
    """B_z at the positions x (any shape)"""
    return b0 * (1.0 + delta * np.sin(2.0 * np.pi * x))


def temperature(temp, epsilon, y):
    """T at the positions y (any shape)"""
    return temp * (1.0 + epsilon * np.sin(2.0 * np.pi * y))


def make_input():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nx", type=int, default=32, help="Cells along x and y")
    parser.add_argument("--nblock", type=int, default=16, help="Meshblock size")
    parser.add_argument("--b0", type=float, default=1.5e4, help="Field B0")
    parser.add_argument("--delta", type=float, default=0.5, help="B_z mode amplitude")
    parser.add_argument("--rho", type=float, default=1.0e-3, help="Gas density")
    parser.add_argument("--temp", type=float, default=1.0e7, help="Temperature (K)")
    parser.add_argument(
        "--epsilon", type=float, default=1.0e-3, help="Temperature mode amplitude"
    )
    parser.add_argument("--eta", type=float, default=1.0e-6, help="Diffusivity scale")
    parser.add_argument("--tlim", type=float, default=2.0e-13, help="Final time")
    parser.add_argument("--nsteps", type=int, default=1, help="Number of steps")
    parser.add_argument(
        "--no_righi_leduc", action="store_true", help="Leave out the Righi-Leduc flux"
    )
    args = parser.parse_args()

    riot.input("riot", problem="region_pgen")
    riot.input("parthenon/job", problem_id="righi_leduc")
    riot.input("parthenon/output0", file_type="hst", dt=-1, dn=1)
    riot.input(
        "parthenon/output1",
        variables=[
            "c.c.bulk.bfield",
            "c.c.bulk.electron_temperature",
            "c.c.bulk.electron_internal_energy",
            "c.c.bulk.internal_energy",
            "c.c.bulk.total_material_energy",
            "gol.righi_leduc",
        ],
        file_type="hdf5",
        dt=2.0 * args.tlim,
    )
    if args.nsteps > 0:
        riot.input(
            "parthenon/time",
            # nlim, since round-off in tlim / nsteps could add a sliver of a step
            nlim=args.nsteps,
            tlim=2.0 * args.tlim,
            dt_force=args.tlim / args.nsteps,
        )
    else:
        riot.input("parthenon/time", tlim=args.tlim)
    riot.input("parthenon/time", integrator="rk2", ncycle_out=100)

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
        model="braginskii",
        eta=args.eta,
        electron_conduction=True,
        electron_conductivity_model="braginskii",
        righi_leduc=not args.no_righi_leduc,
        # Only the forced step
        fractional_change_scale=1.0e10,
    )
    riot.input("generalized_ohm/solver_params", residual_tolerance=1.0e-12)
    riot.input(
        "generalized_ohm/conduction_solver_params",
        residual_tolerance=1.0e-12,
        max_iterations=200,
        print_per_step=False,
    )

    riot.input("regions", file=__file__, name="righi_leduc")
    riot.input(
        "region0",
        name="righi_leduc",
        mask_type="background",
        matid=0,
        file=__file__,
    )
    riot.input(
        "righi_leduc/params",
        rho=args.rho,
        temp=args.temp,
        epsilon=args.epsilon,
        b0=args.b0,
        delta=args.delta,
    )


class righi_leduc:
    def c_m_rho_0(self, pos, rho):
        rho[:] = self.rho

    def c_m_temperature_0(self, pos, temp):
        temp[:] = temperature(self.temp, self.epsilon, pos[:, self.y])

    def c_c_bulk_electron_temperature(self, pos, temp):
        temp[:] = temperature(self.temp, self.epsilon, pos[:, self.y])

    def c_c_bulk_velocity(self, pos, vel):
        vel[:] = 0.0

    def f_b_bfield(self, pos, b):
        # Sampled at the face centers; B_z is uniform along z, so divergence free
        b[:, self.x] = 0.0
        b[:, self.y] = 0.0
        b[:, self.z] = field(self.b0, self.delta, pos[:, self.x])


if __name__ == "__main__":
    # Imported here so the regression test can import the field above without loading
    # singularity_eos
    import riot

    make_input()
    riot.input.generate_input()
