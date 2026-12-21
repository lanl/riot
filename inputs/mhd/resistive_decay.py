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
# Resistive decay of an ABC (Arnold-Beltrami-Childress) field in a periodic box
# [0, 2 pi]^d at rest,
#   B = (sin z + cos y, sin x + cos z, sin y + cos x)    (3D; drop the z terms in 2D).
# curl B = B, so the field is force-free and decays in place as B(t) = B(0) exp(-eta t);
# the magnetic energy decays as exp(-2 eta t) and heats the gas. All three components
# and all edge directions take part.

import argparse
import numpy as np
import riot


def make_input():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nx", type=int, default=32, help="Number of cells per side")
    parser.add_argument("--nblock", type=int, default=16, help="Meshblock size")
    parser.add_argument("--eta", type=float, default=0.05, help="Magnetic diffusivity")
    parser.add_argument("--tlim", type=float, default=2.0, help="Final time")
    parser.add_argument("--3d", dest="three_d", action="store_true", help="3D field")
    parser.add_argument("--amr", action="store_true", help="Refine where B_z > 1")
    parser.add_argument(
        "--implicit", action="store_true", help="Backward Euler resistive step"
    )
    parser.add_argument(
        "--base_block_coarsenings",
        type=int,
        default=0,
        help="Multigrid coarsenings of the root blocks (implicit)",
    )
    args = parser.parse_args()

    nx3 = args.nx if args.three_d else 1
    riot.input("riot", problem="region_pgen")

    riot.input("parthenon/job", problem_id="resistive_decay")

    riot.input("parthenon/output0", file_type="hst", dt=args.tlim / 100)

    riot.input(
        "parthenon/output1",
        variables=[
            "c.c.bulk.rho",
            "c.c.bulk.velocity",
            "c.c.bulk.pressure",
            "c.c.bulk.bfield",
            "c.c.bulk.divb",
            "c.c.bulk.total_material_energy",
        ],
        file_type="hdf5",
        dt=args.tlim,
    )

    riot.input(
        "parthenon/time", nlim=-1, tlim=args.tlim, integrator="rk2", ncycle_out=100
    )

    mesh = dict(nghost=4)
    for d, n in enumerate([args.nx, args.nx, nx3]):
        x = "x" + str(d + 1)
        mesh["n" + x] = n
        mesh[x + "min"] = 0.0
        mesh[x + "max"] = 2.0 * np.pi if n > 1 else 1.0
        mesh["i" + x + "_bc"] = "periodic"
        mesh["o" + x + "_bc"] = "periodic"
    if args.implicit:
        mesh.update(multigrid=True, base_block_coarsenings=args.base_block_coarsenings)
    riot.input("parthenon/mesh", **mesh)
    if args.amr:
        riot.input("parthenon/mesh", refinement="adaptive", numlevel=2)
        riot.input(
            "parthenon/refinement0",
            field="c.c.bulk.bfield",
            vector_i=2,
            method="magnitude",
            refine_tol=1.0,
            derefine_tol=0.5,
        )

    riot.input(
        "parthenon/meshblock",
        nx1=args.nblock,
        nx2=args.nblock,
        nx3=args.nblock if args.three_d else 1,
    )

    riot.input("material0", eos_type="IdealGas", Gamma=5.0 / 3.0, Cv=1.0)

    riot.input("physics", hydro=True, mhd=True, generalized_ohm=True)

    riot.input("hydro", recon="plm", cfl=0.4)
    riot.input(
        "generalized_ohm",
        eta=args.eta,
        mode="implicit" if args.implicit else "explicit",
    )

    riot.input("regions", file=__file__, name="resistive_decay")

    riot.input(
        "region0",
        name="resistive_decay",
        mask_type="background",
        matid=0,
        file=__file__,
    )

    riot.input("resistive_decay/params", three_d=int(args.three_d))


class resistive_decay:
    def c_m_rho_0(self, pos, rho):
        rho[:] = 1.0

    def c_m_pressure_0(self, pos, press):
        press[:] = 10.0

    def c_c_bulk_velocity(self, pos, vel):
        vel[:] = 0.0

    def f_b_vector_potential(self, pos, a):
        # curl B = B, so A = B
        x, y = pos[:, self.x], pos[:, self.y]
        z = pos[:, self.z] if self.three_d else 0.0 * x
        dim3 = float(self.three_d)
        a[:, self.x] = dim3 * np.sin(z) + np.cos(y)
        a[:, self.y] = np.sin(x) + dim3 * np.cos(z)
        a[:, self.z] = np.sin(y) + np.cos(x)


if __name__ == "__main__":
    make_input()
    riot.input.generate_input()
