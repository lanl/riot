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
# The Nernst effect of the generalized Ohm's law, the EMF -chi k_B beta_wedge bhat x
# grad T_e = -u_N x B, with the braginskii resistivity. The plasma is fully ionized
# hydrogen in CGS units (density --rho, temperature --temp) on the periodic square of
# side --length, held at rest without the electron-ion coupling, with
# T_e = T (1 + --amp sin(2 pi x / L)). --case sets the field (Riot units, B_gauss /
# sqrt(4 pi)):
#   compress: B = B0 z. u_N = -nu grad T_e is along x, so the field is expelled from the
#             hot region, at the rate -d_x(u_N,x B_z).
#   advect:   B = B0 (1 + --delta cos(2 pi x / L)) z, so the upwinding of B matters.
#   oblique:  B = B0 (x + y) / sqrt(2), in the plane, so the E_z edges carry the EMF.
#   half:     B = B0 z on the cold half L / 2 < x < L and 0 on the hot half, where the
#             Nernst velocity is finite at B = 0 and carries no field in.
# --eta scales the magnetic diffusivity down, so the field does not diffuse. With
# --free_dt the step is not forced, so the timestep limits of the packages set it.

import argparse
import numpy as np

CASES = ["compress", "advect", "oblique", "half"]


def face_field(case, b0, delta, length, x):
    """(B_x, B_y, B_z) of case at the positions x (any shape)"""
    zero = 0.0 * x
    if case == "compress":
        return zero, zero, zero + b0
    if case == "advect":
        return zero, zero, b0 * (1.0 + delta * np.cos(2.0 * np.pi * x / length))
    if case == "oblique":
        return zero + b0 / np.sqrt(2.0), zero + b0 / np.sqrt(2.0), zero
    return zero, zero, np.where(x >= 0.5 * length, b0, 0.0)


def make_input():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=CASES, default="compress")
    parser.add_argument("--nx", type=int, default=32, help="Cells along x and y")
    parser.add_argument("--nblock", type=int, default=16, help="Meshblock size")
    parser.add_argument("--length", type=float, default=1.0, help="Side of the square")
    parser.add_argument("--b0", type=float, default=1.5e4, help="Field B0")
    parser.add_argument("--delta", type=float, default=0.5, help="B_z mode of advect")
    parser.add_argument("--rho", type=float, default=1.0e-3, help="Gas density")
    parser.add_argument("--temp", type=float, default=1.0e7, help="Temperature (K)")
    parser.add_argument("--amp", type=float, default=0.1, help="T_e mode amplitude")
    parser.add_argument("--eta", type=float, default=1.0e-6, help="Diffusivity scale")
    parser.add_argument("--tlim", type=float, default=2.0e-9, help="Final time")
    parser.add_argument("--nsteps", type=int, default=10, help="Number of steps")
    parser.add_argument("--free_dt", action="store_true", help="Do not force the step")
    args = parser.parse_args()

    riot.input("riot", problem="region_pgen")
    riot.input("parthenon/job", problem_id="nernst")
    riot.input("parthenon/output0", file_type="hst", dt=-1, dn=1)
    riot.input(
        "parthenon/output1",
        variables=[
            "c.c.bulk.bfield",
            "c.c.bulk.electron_temperature",
            "c.c.bulk.electron_internal_energy",
            "c.c.bulk.internal_energy",
            "c.c.bulk.total_material_energy",
            "c.c.bulk.nernst_coefficient",
        ],
        file_type="hdf5",
        dt=-1,
        dn=1,
    )
    time = dict(
        # nlim, since round-off in tlim / nsteps could add a sliver of a step
        nlim=args.nsteps,
        tlim=2.0 * args.tlim,
        integrator="rk2",
        ncycle_out=100,
    )
    if not args.free_dt:
        time["dt_force"] = args.tlim / args.nsteps
    riot.input("parthenon/time", **time)

    mesh = dict(nghost=4, multigrid=True)
    for d, n in enumerate([args.nx, args.nx, 1]):
        x = "x" + str(d + 1)
        mesh["n" + x] = n
        mesh[x + "min"] = 0.0
        mesh[x + "max"] = args.length if d < 2 else args.length / args.nx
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
        nernst=True,
    )
    riot.input("generalized_ohm/solver_params", residual_tolerance=1.0e-12)

    riot.input("regions", file=__file__, name="nernst")
    riot.input(
        "region0",
        name="nernst",
        mask_type="background",
        matid=0,
        file=__file__,
    )
    riot.input(
        "nernst/params",
        case=args.case,
        length=args.length,
        rho=args.rho,
        temp=args.temp,
        amp=args.amp,
        b0=args.b0,
        delta=args.delta,
    )


class nernst:
    def c_m_rho_0(self, pos, rho):
        rho[:] = self.rho

    def c_m_temperature_0(self, pos, temp):
        temp[:] = self.temp

    def c_c_bulk_electron_temperature(self, pos, temp):
        shape = np.sin(2.0 * np.pi * pos[:, self.x] / self.length)
        temp[:] = self.temp * (1.0 + self.amp * shape)

    def c_c_bulk_velocity(self, pos, vel):
        vel[:] = 0.0

    def f_b_bfield(self, pos, b):
        # Sampled at the face centers. Each component is uniform along its own direction,
        # so the discrete divergence vanishes.
        bx, by, bz = face_field(
            self.case, self.b0, self.delta, self.length, pos[:, self.x]
        )
        b[:, self.x] = bx
        b[:, self.y] = by
        b[:, self.z] = bz


if __name__ == "__main__":
    # Imported here so the regression test can import the fields above without loading
    # singularity_eos
    import riot

    make_input()
    riot.input.generate_input()
