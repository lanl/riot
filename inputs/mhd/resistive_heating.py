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
# Ohmic heating by the resistive diffusion of B_y = B0 + b1 sin(2 pi x) in a periodic
# slab 0 < x < 1 with constant eta. The perturbation decays as exp(-eta k^2 t), and the
# internal energy gained per unit volume is the Ohmic heating
#   int eta J^2 dt = b1^2 cos^2(k x) (1 - exp(-2 eta k^2 t)) / 2,
# while the local loss of magnetic energy, -d(B^2/2), is dominated by B0 b1 sin(k x).
# The two differ by the divergence of the Poynting flux eta J x B, so with B0 >> b1 the
# heating profile shows whether the energy flux carries it. The gas is heavy, so the
# magnetic pressure gradient barely moves it; --fixed_fluid holds it in place
# (implicit runs only, as the explicit EMF is part of the hydro step). With --ionization
# the heating goes to the electrons of a fully ionized plasma. --spitzer (which implies
# --ionization) uses the Spitzer diffusivity, --eta times its value at the temperature
# --temp, in CGS units: fully ionized hydrogen of density --rho, lengths in cm and times
# in s. The heating is negligible next to the thermal energy, so the diffusivity stays
# uniform.

import argparse
import numpy as np


def ohmic_heating(x, t, eta, b1):
    """Internal energy per unit volume gained by time t"""
    k = 2.0 * np.pi
    return 0.5 * b1**2 * np.cos(k * x) ** 2 * (1.0 - np.exp(-2.0 * eta * k**2 * t))


def make_input():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nx", type=int, default=128, help="Number of cells along x")
    parser.add_argument("--nblock", type=int, default=32, help="Meshblock size along x")
    parser.add_argument("--eta", type=float, default=0.01, help="Magnetic diffusivity")
    parser.add_argument("--b0", type=float, default=1.0, help="Uniform field B0")
    parser.add_argument("--b1", type=float, default=0.01, help="Perturbation b1")
    parser.add_argument("--rho", type=float, default=1.0e8, help="Gas density")
    parser.add_argument("--tlim", type=float, default=1.0, help="Final time")
    parser.add_argument(
        "--nsteps", type=int, default=100, help="Number of steps (with --fixed_fluid)"
    )
    parser.add_argument(
        "--implicit", action="store_true", help="Backward Euler resistive step"
    )
    parser.add_argument(
        "--fixed_fluid", action="store_true", help="Hold the gas at rest (implicit)"
    )
    parser.add_argument(
        "--ionization", action="store_true", help="Fully ionized, heating the electrons"
    )
    parser.add_argument(
        "--spitzer", action="store_true", help="Spitzer diffusivity, in CGS units"
    )
    parser.add_argument(
        "--temp", type=float, default=1.0e7, help="Temperature (K), with --spitzer"
    )
    args = parser.parse_args()
    args.ionization = args.ionization or args.spitzer

    riot.input("riot", problem="region_pgen")
    riot.input("parthenon/job", problem_id="resistive_heating")
    riot.input("parthenon/output0", file_type="hst", dt=-1, dn=1)
    riot.input(
        "parthenon/output1",
        variables=[
            "c.c.bulk.bfield",
            "c.c.bulk.internal_energy",
            "c.c.bulk.total_material_energy",
        ]
        + (["c.c.bulk.electron_internal_energy"] if args.ionization else [])
        + (["c.c.bulk.Deta"] if args.spitzer else []),
        file_type="hdf5",
        dt=args.tlim,
    )
    time = dict(nlim=-1, tlim=args.tlim, integrator="rk2", ncycle_out=100)
    if args.fixed_fluid:
        time.update(dt_ceil=args.tlim / args.nsteps)
    riot.input("parthenon/time", **time)

    mesh = dict(nghost=4)
    for d, n in enumerate([args.nx, 1, 1]):
        x = "x" + str(d + 1)
        mesh["n" + x] = n
        mesh[x + "min"] = 0.0
        mesh[x + "max"] = 1.0 if d == 0 else 1.0 / args.nx
        mesh["i" + x + "_bc"] = "periodic"
        mesh["o" + x + "_bc"] = "periodic"
    if args.implicit:
        mesh.update(multigrid=True)
    riot.input("parthenon/mesh", **mesh)
    riot.input("parthenon/meshblock", nx1=args.nblock, nx2=1, nx3=1)

    eos = dict(eos_type="IdealGas", Gamma=5.0 / 3.0, Cv=1.0)
    pressure = 1.0
    if args.spitzer:
        # 3/2 (Z + 1) k_B N_A / A of hydrogen
        const = riot.constants()
        eos.update(Cv=3.0 * const.kb * const.na)
        pressure = (eos["Gamma"] - 1.0) * args.rho * eos["Cv"] * args.temp
    if args.ionization:
        riot.input("material0", eos="plasma", electron_eos="plasma")
        riot.input(
            "plasma", zsplit=True, mean_atomic_mass=1.0, mean_atomic_number=1.0, **eos
        )
        riot.input("ionization", fully_ionized=True, root_tol=1.0e-20)
    else:
        riot.input("material0", **eos)

    riot.input(
        "physics",
        hydro=True,
        mhd=True,
        generalized_ohm=True,
        ionization=args.ionization,
        fixed_fluid=args.fixed_fluid,
    )

    riot.input("hydro", recon="plm", cfl=0.4)
    riot.input(
        "generalized_ohm",
        eta=args.eta,
        mode="implicit" if args.implicit else "explicit",
        model="spitzer" if args.spitzer else "constant",
    )
    riot.input("generalized_ohm/solver_params", residual_tolerance=1.0e-12)

    riot.input("regions", file=__file__, name="resistive_heating")
    riot.input(
        "region0",
        name="resistive_heating",
        mask_type="background",
        matid=0,
        file=__file__,
    )
    riot.input(
        "resistive_heating/params",
        rho=args.rho,
        pressure=pressure,
        b0=args.b0,
        b1=args.b1,
    )


class resistive_heating:
    def c_m_rho_0(self, pos, rho):
        rho[:] = self.rho

    def c_m_pressure_0(self, pos, press):
        press[:] = self.pressure

    def c_c_bulk_velocity(self, pos, vel):
        vel[:] = 0.0

    def f_b_bfield(self, pos, b):
        # B_y sits on the y faces, at the cell centers in x
        b[:] = 0.0
        b[:, self.y] = self.b0 + self.b1 * np.sin(2.0 * np.pi * pos[:, self.x])


if __name__ == "__main__":
    # Imported here so the regression test can import the analytic solution above
    # without loading singularity_eos
    import riot

    make_input()
    riot.input.generate_input()
