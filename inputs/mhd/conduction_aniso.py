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
# Decay of an electron temperature mode in a uniform field, with the conductivity tensor
# of the braginskii model, kappa_par along B and kappa_perp across it. The plasma is fully
# ionized hydrogen in CGS units (density --rho, temperature --temp) on the periodic unit
# square, held at rest without the resistivity, so B is fixed, and without the
# electron-ion coupling, with
#   T_e = T (1 + --amp sin(k . x)),  k = 2 pi (1, 1),
# in the uniform field B0 bhat0 (Riot units, B_gauss / sqrt(4 pi)), which sets the Hall
# parameter. --bdir is bhat0: z or perp = (1, -1, 0) / sqrt(2) across k, par = (1, 1, 0)
# / sqrt(2) along it, or x. --amp << 1, so the conductivity stays uniform and the mode
# decays at a rate between kappa_perp k^2 and kappa_par k^2. --model spitzer runs the
# isotropic Spitzer-Harm conductivity instead, and --newton the Newton Jacobian. --noise n
# adds --amp times a sum of the modes up to wavenumber 2 pi n along x and y with random
# amplitudes and phases, to test the solver on a broad spectrum.

import argparse
import numpy as np

DIRECTIONS = {
    "z": np.array([0.0, 0.0, 1.0]),
    "perp": np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0),
    "par": np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0),
    "x": np.array([1.0, 0.0, 0.0]),
}


def mode_shape(x, y):
    """sin(k . x) of the mode at the points (x, y)"""
    return np.sin(2.0 * np.pi * (x + y))


def noise(x, y, n):
    """Sum of the modes up to wavenumber 2 pi n along x and y, with a fixed seed"""
    rng = np.random.default_rng(1)
    out = np.zeros_like(x)
    for m in range(n + 1):
        for l in range(-n, n + 1):
            a, phase = rng.uniform(-1.0, 1.0), rng.uniform(0.0, 2.0 * np.pi)
            out += a * np.cos(2.0 * np.pi * (m * x + l * y) + phase)
    return out


def make_input():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nx", type=int, default=32, help="Cells along x and y")
    parser.add_argument("--nblock", type=int, default=16, help="Meshblock size")
    parser.add_argument(
        "--coarsenings",
        type=int,
        default=0,
        help="Block coarsenings of the multigrid levels below the root grid",
    )
    parser.add_argument("--b0", type=float, default=1.5e4, help="Uniform field B0")
    parser.add_argument("--bdir", choices=list(DIRECTIONS), default="z", help="bhat0")
    parser.add_argument(
        "--model", choices=["braginskii", "spitzer"], default="braginskii"
    )
    parser.add_argument("--rho", type=float, default=1.0e-3, help="Gas density")
    parser.add_argument("--temp", type=float, default=1.0e7, help="Temperature (K)")
    parser.add_argument("--amp", type=float, default=1.0e-4, help="Mode amplitude")
    parser.add_argument("--tlim", type=float, default=2.0e-9, help="Final time")
    parser.add_argument("--nsteps", type=int, default=10, help="Number of steps")
    parser.add_argument("--newton", action="store_true", help="Newton Jacobian")
    parser.add_argument("--noise", type=int, default=0, help="Modes of the noise")
    args = parser.parse_args()

    riot.input("riot", problem="region_pgen")
    riot.input("parthenon/job", problem_id="conduction_aniso")
    riot.input("parthenon/output0", file_type="hst", dt=-1, dn=1)
    riot.input(
        "parthenon/output1",
        variables=[
            "c.c.bulk.electron_temperature",
            "c.c.bulk.electron_internal_energy",
            "c.c.bulk.internal_energy",
            "c.c.bulk.total_material_energy",
            "gol.Dcell",
            "gol.diag_loc",
        ]
        + (["gol.Daniso"] if args.model == "braginskii" else []),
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
    if args.coarsenings > 0:
        mesh.update(base_block_coarsenings=args.coarsenings)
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
        resistivity=False,
        electron_conduction=True,
        electron_conductivity_model=args.model,
        electron_conduction_newton=args.newton,
        # Only the forced step
        fractional_change_scale=1.0e10,
    )
    riot.input(
        "generalized_ohm/conduction_solver_params",
        residual_tolerance=1.0e-12,
        max_iterations=200,
        print_per_step=False,
    )

    riot.input("regions", file=__file__, name="conduction_aniso")
    riot.input(
        "region0",
        name="conduction_aniso",
        mask_type="background",
        matid=0,
        file=__file__,
    )
    b0 = args.b0 * DIRECTIONS[args.bdir]
    riot.input(
        "conduction_aniso/params",
        rho=args.rho,
        temp=args.temp,
        amp=args.amp,
        b0x=b0[0],
        b0y=b0[1],
        b0z=b0[2],
        noise_modes=args.noise,
    )


class conduction_aniso:
    def c_m_rho_0(self, pos, rho):
        rho[:] = self.rho

    def c_m_temperature_0(self, pos, temp):
        temp[:] = self.temp

    def c_c_bulk_electron_temperature(self, pos, temp):
        x, y = pos[:, self.x], pos[:, self.y]
        shape = mode_shape(x, y)
        if self.noise_modes > 0:
            shape += noise(x, y, self.noise_modes)
        temp[:] = self.temp * (1.0 + self.amp * shape)

    def c_c_bulk_velocity(self, pos, vel):
        vel[:] = 0.0

    def f_b_bfield(self, pos, b):
        b[:, self.x] = self.b0x
        b[:, self.y] = self.b0y
        b[:, self.z] = self.b0z


if __name__ == "__main__":
    # Imported here so the regression test can import the mode above without loading
    # singularity_eos
    import riot

    make_input()
    riot.input.generate_input()
