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
# Resistive decay of a toroidal field in cylindrical (r, z) coordinates (requires a build
# with PARTHENON_COORDINATES=UniformCylindrical), on r in [0, 2] with z periodic:
#   B_phi = B0 r sin(k z).
# B_phi = r f(z) has no radial diffusion, (lap - 1/r^2) r = 0, so the field decays in
# place as exp(-eta k^2 t), right up to the axis. The outer boundary (outflow) is not
# consistent with this solution, so compare only for r <= 1 at times where its influence
# has not diffused that far. The field is weak, so the pinch force is negligible.
#
# With --poloidal the field is instead the curl of A_phi = B0 r sin(k z),
#   B_r = -k B0 r cos(k z),  B_z = 2 B0 sin(k z),
# which decays at the same rate, since curl commutes with the vector Laplacian. B_r is
# odd and B_z is nonzero on the axis.

import argparse
import numpy as np
import riot

B0 = 1.0e-2


def make_input():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nr", type=int, default=64, help="Number of cells in r")
    parser.add_argument("--eta", type=float, default=0.02, help="Magnetic diffusivity")
    parser.add_argument("--tlim", type=float, default=1.0, help="Final time")
    parser.add_argument("--poloidal", action="store_true", help="Poloidal field")
    parser.add_argument(
        "--implicit", action="store_true", help="Backward Euler resistive step"
    )
    args = parser.parse_args()

    riot.input("riot", problem="region_pgen")

    riot.input("parthenon/job", problem_id="resistive_rz")

    riot.input("parthenon/output0", file_type="hst", dt=0.02)

    riot.input(
        "parthenon/output1",
        variables=["c.c.bulk.velocity", "c.c.bulk.bcc", "c.c.bulk.divb"],
        file_type="hdf5",
        dt=args.tlim,
    )

    riot.input(
        "parthenon/time", nlim=-1, tlim=args.tlim, integrator="rk2", ncycle_out=100
    )

    riot.input(
        "parthenon/mesh",
        nghost=4,
        nx1=args.nr,
        x1min=0.0,
        x1max=2.0,
        ix1_bc="reflecting",
        ox1_bc="outflow",
        nx2=args.nr // 2,
        x2min=0.0,
        x2max=1.0,
        ix2_bc="periodic",
        ox2_bc="periodic",
        nx3=1,
        x3min=0.0,
        x3max=2.0 * np.pi,
        ix3_bc="periodic",
        ox3_bc="periodic",
        multigrid=args.implicit,
    )

    riot.input("parthenon/meshblock", nx1=16, nx2=16, nx3=1)

    riot.input("material0", eos_type="IdealGas", Gamma=5.0 / 3.0, Cv=1.0)

    riot.input("physics", hydro=True)

    riot.input(
        "hydro",
        recon="plm",
        cfl=0.4,
        mhd=True,
        resistivity=args.eta,
        resistivity_mode="implicit" if args.implicit else "explicit",
    )

    name = "resistive_rz_poloidal" if args.poloidal else "resistive_rz"
    riot.input("regions", file=__file__, name=name)

    riot.input(
        "region0",
        name=name,
        mask_type="background",
        matid=0,
        file=__file__,
    )


class resistive_rz_gas:
    # Cartesian convention in the x-z plane: pos = (r, 0, z) and vector components
    # (B_r, B_phi, B_z), indexed by self.x, self.y, self.z
    def c_m_rho_0(self, pos, rho):
        rho[:] = 1.0

    def c_m_pressure_0(self, pos, press):
        press[:] = 1.0

    def c_c_bulk_velocity(self, pos, vel):
        vel[:] = 0.0


class resistive_rz(resistive_rz_gas):
    def f_b_bfield(self, pos, b):
        b[:, :] = 0.0
        b[:, self.y] = B0 * pos[:, self.x] * np.sin(2.0 * np.pi * pos[:, self.z])


class resistive_rz_poloidal(resistive_rz_gas):
    def f_b_vector_potential(self, pos, a):
        a[:, :] = 0.0
        a[:, self.y] = B0 * pos[:, self.x] * np.sin(2.0 * np.pi * pos[:, self.z])


if __name__ == "__main__":
    make_input()
    riot.input.generate_input()
