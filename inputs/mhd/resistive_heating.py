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
# (implicit runs only, as the explicit EMF is part of the hydro step).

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
        "--mixed",
        choices=["constant", "spitzer"],
        nargs="?",
        const="constant",
        help="Use two frozen materials with the chosen resistivity",
    )
    args = parser.parse_args()

    riot.input("riot", problem="region_pgen")
    riot.input("parthenon/job", problem_id="resistive_heating")
    riot.input("parthenon/output0", file_type="hst", dt=-1, dn=1)
    variables = [
        "c.c.bulk.bfield",
        "c.c.bulk.internal_energy",
        "c.c.bulk.total_material_energy",
    ]
    if args.mixed:
        variables.append("c.c.mat.total_material_energy")
    if args.mixed == "spitzer":
        variables.extend(["c.c.bulk.electron_internal_energy", "c.c.bulk.Deta"])
    riot.input("parthenon/output1", variables=variables, file_type="hdf5", dt=args.tlim)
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

    riot.input("material0", eos_type="IdealGas", Gamma=5.0 / 3.0, Cv=1.0)

    riot.input(
        "physics", hydro=True, mhd=True, resistivity=True, fixed_fluid=args.fixed_fluid
    )

    riot.input("hydro", recon="plm", cfl=0.4)
    riot.input(
        "resistivity", eta=args.eta, mode="implicit" if args.implicit else "explicit"
    )
    riot.input("resistivity/solver_params", residual_tolerance=1.0e-12)

    riot.input("regions", file=__file__, name="resistive_heating")
    riot.input(
        "region0",
        name="resistive_heating",
        mask_type="background",
        matid=0,
        file=__file__,
    )
    riot.input("resistive_heating/params", rho=args.rho, b0=args.b0, b1=args.b1)
    if args.mixed:
        riot.input("material1", eos_type="IdealGas", Gamma=5.0 / 3.0, Cv=1.0)
        riot.input("closure", pressure="frozen", thermal="frozen")
        riot.input("regions", apply_closure=False)
        riot.input("hydro", temp_floor=1.0e-12)
        riot.input(
            "region0",
            matid=[0, 1],
            c_c_mat_volume_fraction_0=0.25,
            c_c_mat_volume_fraction_1=0.75,
            c_m_rho_1=3.0 * args.rho,
            c_m_pressure_1=1.0,
        )

    if args.mixed == "spitzer":
        riot.input("physics", ionization=True)
        riot.input(
            "ionization",
            fully_ionized=True,
            coulomb_logarithm="lee_moore",
            electron_ion_coupling=False,
            ion_thermal_conduction=False,
            electron_thermal_conduction=False,
        )
        riot.input("resistivity", model="spitzer", eta=1.0, eta_max=args.eta)
        te = 2.0e5
        cv = 1.0e8
        riot.input("electrons", eos_type="IdealGas", Gamma=5.0 / 3.0, Cv=cv)
        riot.input("region0", c_c_bulk_electron_temperature=te)
        for m, z, rho, ti in [(0, 1, args.rho, te), (1, 4, 3.0 * args.rho, 3.0 * te)]:
            riot.input(
                f"material{m}",
                Cv=cv,
                electron_eos="electrons",
                mean_atomic_mass=2.0 * z,
                mean_atomic_number=z,
            )
            riot.input(
                "region0", **{f"c_m_pressure_{m}": (2.0 / 3.0) * rho * cv * (ti + te)}
            )


class resistive_heating:
    def c_m_rho_0(self, pos, rho):
        rho[:] = self.rho

    def c_m_pressure_0(self, pos, press):
        press[:] = 1.0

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
