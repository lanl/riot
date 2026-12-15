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
# Resistive decay of a Fourier mode across a strong uniform field, with the tensor
# diffusivity of the braginskii model, D_par along B and D_perp across it. The plasma is
# fully ionized hydrogen in CGS units (density --rho, temperature --temp) on the periodic
# unit square, held at rest (--fixed_fluid, implicit runs only), with
#   B = B0 bhat0 + b1 e sin(k . x),  k = 2 pi (1, 1),
# e perpendicular to k, so B is divergence free on the grid. The field B0 (Riot units,
# B_gauss / sqrt(4 pi)) sets the Hall parameter. b1 << B0, so the diffusivity stays
# uniform and the current J = curl B, along k x e, decays at D_par k^2 if it is along
# bhat0 and at D_perp k^2 if it is across. --bdir is bhat0, z or diag = (1, -1, 0) /
# sqrt(2), and --mode is e, z or inplane = (1, -1, 0) / sqrt(2): the current is along z
# for the inplane mode and along diag for the z mode. --model spitzer runs the isotropic
# Spitzer diffusivity, --eta times its value, instead. --noise n adds b1 times a sum of
# the B_z modes up to wavenumber 2 pi n along x and y with random amplitudes and phases,
# whose currents are all in the plane, to test the solver on a broad spectrum.

import argparse
import numpy as np

DIRECTIONS = {
    "z": np.array([0.0, 0.0, 1.0]),
    "diag": np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0),
    "inplane": np.array([1.0, -1.0, 0.0]) / np.sqrt(2.0),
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
    parser.add_argument("--b0", type=float, default=3.3e4, help="Uniform field B0")
    parser.add_argument("--b1", type=float, default=33.0, help="Perturbation b1")
    parser.add_argument("--bdir", choices=["z", "diag"], default="z", help="bhat0")
    parser.add_argument("--mode", choices=["z", "inplane"], default="z", help="e")
    parser.add_argument(
        "--model", choices=["braginskii", "spitzer"], default="braginskii"
    )
    parser.add_argument("--eta", type=float, default=1.0, help="Diffusivity multiplier")
    parser.add_argument("--rho", type=float, default=1.0e-3, help="Gas density")
    parser.add_argument("--temp", type=float, default=1.0e7, help="Temperature (K)")
    parser.add_argument("--tlim", type=float, default=5.0e-5, help="Final time")
    parser.add_argument(
        "--nsteps", type=int, default=20, help="Number of steps (with --fixed_fluid)"
    )
    parser.add_argument(
        "--explicit", action="store_true", help="Explicit EMF in the hydro step"
    )
    parser.add_argument("--noise", type=int, default=0, help="Modes of the noise")
    args = parser.parse_args()

    riot.input("riot", problem="region_pgen")
    riot.input("parthenon/job", problem_id="resistive_aniso")
    riot.input("parthenon/output0", file_type="hst", dt=-1, dn=1)
    riot.input(
        "parthenon/output1",
        variables=[
            "c.c.bulk.bfield",
            "c.c.bulk.internal_energy",
            "c.c.bulk.electron_internal_energy",
            "c.c.bulk.total_material_energy",
            "c.c.bulk.Deta",
        ]
        + (["c.c.bulk.Deta_aniso"] if args.model == "braginskii" else []),
        file_type="hdf5",
        dt=args.tlim,
    )
    time = dict(nlim=-1, tlim=args.tlim, integrator="rk2", ncycle_out=100)
    if not args.explicit:
        time.update(dt_ceil=args.tlim / args.nsteps)
    riot.input("parthenon/time", **time)

    mesh = dict(nghost=4)
    for d, n in enumerate([args.nx, args.nx, 1]):
        x = "x" + str(d + 1)
        mesh["n" + x] = n
        mesh[x + "min"] = 0.0
        mesh[x + "max"] = 1.0 if d < 2 else 1.0 / args.nx
        mesh["i" + x + "_bc"] = "periodic"
        mesh["o" + x + "_bc"] = "periodic"
    if not args.explicit:
        mesh.update(multigrid=True)
    if args.coarsenings > 0:
        mesh.update(base_block_coarsenings=args.coarsenings)
    riot.input("parthenon/mesh", **mesh)
    riot.input("parthenon/meshblock", nx1=args.nblock, nx2=args.nblock, nx3=1)

    # 3/2 (Z + 1) k_B N_A / A of hydrogen
    const = riot.constants()
    eos = dict(eos_type="IdealGas", Gamma=5.0 / 3.0, Cv=3.0 * const.kb * const.na)
    pressure = (eos["Gamma"] - 1.0) * args.rho * eos["Cv"] * args.temp
    riot.input("material0", eos="plasma", electron_eos="plasma")
    riot.input(
        "plasma", zsplit=True, mean_atomic_mass=1.0, mean_atomic_number=1.0, **eos
    )
    riot.input("ionization", fully_ionized=True, root_tol=1.0e-20)

    riot.input(
        "physics",
        hydro=True,
        mhd=True,
        generalized_ohm=True,
        ionization=True,
        fixed_fluid=not args.explicit,
    )

    riot.input("hydro", recon="plm", cfl=0.4)
    riot.input(
        "generalized_ohm",
        eta=args.eta,
        mode="explicit" if args.explicit else "implicit",
        model=args.model,
    )
    riot.input("generalized_ohm/solver_params", residual_tolerance=1.0e-12)

    riot.input("regions", file=__file__, name="resistive_aniso")
    riot.input(
        "region0",
        name="resistive_aniso",
        mask_type="background",
        matid=0,
        file=__file__,
    )
    b0 = args.b0 * DIRECTIONS[args.bdir]
    b1 = args.b1 * DIRECTIONS[args.mode]
    riot.input(
        "resistive_aniso/params",
        rho=args.rho,
        pressure=pressure,
        b0x=b0[0],
        b0y=b0[1],
        b0z=b0[2],
        b1x=b1[0],
        b1y=b1[1],
        b1z=b1[2],
        noise_b1=args.b1 if args.noise > 0 else 0.0,
        noise_modes=args.noise,
    )


class resistive_aniso:
    def c_m_rho_0(self, pos, rho):
        rho[:] = self.rho

    def c_m_pressure_0(self, pos, press):
        press[:] = self.pressure

    def c_c_bulk_velocity(self, pos, vel):
        vel[:] = 0.0

    def f_b_bfield(self, pos, b):
        # Sampled at the face centers, so the discrete divergence of the mode vanishes
        s = mode_shape(pos[:, self.x], pos[:, self.y])
        b[:, self.x] = self.b0x + self.b1x * s
        b[:, self.y] = self.b0y + self.b1y * s
        b[:, self.z] = self.b0z + self.b1z * s
        if self.noise_modes > 0:
            b[:, self.z] += self.noise_b1 * noise(
                pos[:, self.x], pos[:, self.y], self.noise_modes
            )


if __name__ == "__main__":
    # Imported here so the regression test can import the mode above without loading
    # singularity_eos
    import riot

    make_input()
    riot.input.generate_input()
