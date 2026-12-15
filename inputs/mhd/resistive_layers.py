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
# Resistive decay of a field B_y(x) through two layers of different diffusivity in a
# periodic slab 0 < x < 1. The gas has density 1 for x < 1/2 and contrast^(1/alpha)
# above, so the power law diffusivity eta = eta (rho)^-alpha is eta in the light layer
# and eta / contrast in the dense one. The discrete field obeys
#   dB_i/dt = [eta_{i+1/2} (B_{i+1} - B_i) - eta_{i-1/2} (B_i - B_{i-1})] / dx^2,
# with eta_{i-1/2} the harmonic mean of the two cells on the edge between them. B_y
# starts as the slowest decaying eigenvector of this operator, so it keeps its shape
# and decays by exactly 1 / (1 + lam dt) per backward Euler step. --fixed_fluid holds
# the gas in place (implicit runs only, as the explicit EMF is part of the hydro step).

import argparse
import numpy as np


def layer_eta(nx, eta, contrast):
    """Cell magnetic diffusivity of the two layers"""
    return np.where(np.arange(nx) < nx // 2, eta, eta / contrast)


def layer_mode(nx, eta, contrast):
    """Slowest decaying discrete mode (lam, B) of the periodic layers, max |B| = 1"""
    dx = 1.0 / nx
    eta_c = layer_eta(nx, eta, contrast)
    # Harmonic mean on the edge at the lower face of each cell
    eta_e = 2.0 / (1.0 / eta_c + 1.0 / np.roll(eta_c, 1))
    lap = np.zeros((nx, nx))
    for i in range(nx):
        lo, hi = eta_e[i], eta_e[(i + 1) % nx]
        lap[i, i] -= lo + hi
        lap[i, (i - 1) % nx] += lo
        lap[i, (i + 1) % nx] += hi
    lam, vec = np.linalg.eigh(-lap / dx**2)
    # The first mode is the uniform field, which does not decay
    mode = vec[:, 1]
    return lam[1], mode / np.abs(mode).max()


def make_input():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nx", type=int, default=64, help="Number of cells along x")
    parser.add_argument("--ny", type=int, default=1, help="Number of cells along y")
    parser.add_argument("--nblock", type=int, default=16, help="Meshblock size along x")
    parser.add_argument(
        "--eta", type=float, default=1.0, help="Magnetic diffusivity of the light layer"
    )
    parser.add_argument(
        "--contrast", type=float, default=10.0, help="Ratio of the layer diffusivities"
    )
    parser.add_argument(
        "--alpha", type=float, default=1.0, help="Exponent of the power law in rho"
    )
    parser.add_argument(
        "--decay", type=float, default=1.0, help="Final time times the decay rate lam"
    )
    parser.add_argument(
        "--nsteps", type=int, default=20, help="Number of steps (with --fixed_fluid)"
    )
    parser.add_argument("--b0", type=float, default=1.0e-3, help="Field amplitude")
    parser.add_argument(
        "--implicit", action="store_true", help="Backward Euler resistive step"
    )
    parser.add_argument(
        "--fixed_fluid", action="store_true", help="Hold the gas at rest (implicit)"
    )
    parser.add_argument(
        "--base_block_coarsenings",
        type=int,
        default=0,
        help="Multigrid coarsenings of the root blocks (implicit)",
    )
    args = parser.parse_args()

    lam, _ = layer_mode(args.nx, args.eta, args.contrast)
    tlim = args.decay / lam

    riot.input("riot", problem="region_pgen")
    riot.input("parthenon/job", problem_id="resistive_layers")
    riot.input("parthenon/output0", file_type="hst", dt=-1, dn=1)
    riot.input(
        "parthenon/output1",
        variables=["c.c.bulk.rho", "c.c.bulk.bfield", "c.c.bulk.divb"],
        file_type="hdf5",
        dt=tlim,
    )
    time = dict(nlim=-1, tlim=tlim, integrator="rk2", ncycle_out=100)
    if args.fixed_fluid:
        time.update(dt_ceil=tlim / args.nsteps)
    riot.input("parthenon/time", **time)

    mesh = dict(nghost=4)
    for d, n in enumerate([args.nx, args.ny, 1]):
        x = "x" + str(d + 1)
        mesh["n" + x] = n
        mesh[x + "min"] = 0.0
        mesh[x + "max"] = 1.0 if d == 0 else float(n) / args.nx
        mesh["i" + x + "_bc"] = "periodic"
        mesh["o" + x + "_bc"] = "periodic"
    if args.implicit:
        mesh.update(multigrid=True, base_block_coarsenings=args.base_block_coarsenings)
    riot.input("parthenon/mesh", **mesh)
    riot.input("parthenon/meshblock", nx1=args.nblock, nx2=args.ny, nx3=1)

    riot.input("material0", eos_type="IdealGas", Gamma=5.0 / 3.0, Cv=1.0)

    riot.input(
        "physics",
        hydro=True,
        mhd=True,
        generalized_ohm=True,
        fixed_fluid=args.fixed_fluid,
    )

    riot.input("hydro", recon="plm", cfl=0.4)
    riot.input(
        "generalized_ohm",
        eta=args.eta,
        model="power_law",
        rho0=1.0,
        exponent=args.alpha,
        mode="implicit" if args.implicit else "explicit",
    )
    riot.input("generalized_ohm/solver_params", residual_tolerance=1.0e-12)

    riot.input("regions", file=__file__, name="resistive_layers")
    riot.input(
        "region0",
        name="resistive_layers",
        mask_type="background",
        matid=0,
        file=__file__,
    )
    riot.input(
        "resistive_layers/params",
        nx=args.nx,
        eta=args.eta,
        contrast=args.contrast,
        alpha=args.alpha,
        b0=args.b0,
    )


class resistive_layers:
    def c_m_rho_0(self, pos, rho):
        rho[:] = np.where(
            pos[:, self.x] < 0.5, 1.0, self.contrast ** (1.0 / self.alpha)
        )

    def c_m_pressure_0(self, pos, press):
        press[:] = 1.0

    def c_c_bulk_velocity(self, pos, vel):
        vel[:] = 0.0

    def f_b_bfield(self, pos, b):
        _, mode = layer_mode(self.nx, self.eta, self.contrast)
        # B_y sits on the y faces, at the cell centers in x
        i = np.clip(np.floor(pos[:, self.x] * self.nx).astype(int), 0, self.nx - 1)
        b[:] = 0.0
        b[:, self.y] = self.b0 * mode[i]


if __name__ == "__main__":
    # Imported here so the regression test can import the analytic solution above
    # without loading singularity_eos
    import riot

    make_input()
    riot.input.generate_input()
