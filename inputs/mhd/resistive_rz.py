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
#
# With --soak an axial field B_z = B0 soaks into a conductor r < a = 1/2 (density 1,
# diffusivity eta) from a near vacuum (density 1 / contrast, so diffusivity eta contrast
# through the power law) that starts at B_z = 0 inside. The gas is held fixed and the
# step is implicit. The outer boundary has J_phi = 0, so the total flux is conserved and
# the vacuum field falls as it soaks in. As the contrast grows the vacuum field is
# uniform, and the core field is the series of soak_field. The contrast is kept to 1e3
# because the outflow boundary copies B_phi, so E_z = eta B_phi / r there and a round-off
# B_phi grows at a rate ~ eta / (r dr) in the vacuum (|B_phi| > B0 by t = 1.25 at
# contrast 1e4 and nr = 128).

import argparse
import numpy as np
from scipy.optimize import brentq
from scipy.special import j0, j1

B0 = 1.0e-2
RMAX = 2.0
A_CORE = 0.5


def soak_field(r, t, eta, nmodes=400, nsteps=None):
    """B_z(r <= a, t) of the soak problem for an infinite vacuum diffusivity. The core
    modes J0(k r) meet a uniform vacuum field holding the rest of the flux, so k solves
    (R^2 - a^2) k J0(k a) + 2 a J1(k a) = 0. They are orthogonal under
    int_0^a f g r dr + (R^2 - a^2) f(a) g(a) / 2, which gives their amplitudes. With
    nsteps the modes decay by the backward Euler factor of nsteps equal steps."""
    a, R = A_CORE, RMAX
    w = 0.5 * (R**2 - a**2)
    f = lambda k: 2.0 * w * k * j0(k * a) + 2.0 * a * j1(k * a)
    grid = np.linspace(1.0e-6, (nmodes + 2) * np.pi / a, 40 * (nmodes + 2))
    vals = f(grid)
    ks = [
        brentq(f, grid[i], grid[i + 1])
        for i in np.nonzero(vals[:-1] * vals[1:] < 0.0)[0][:nmodes]
    ]
    b = np.full_like(r, B0 * w / (0.5 * R**2))
    for k in ks:
        J0a, J1a = j0(k * a), j1(k * a)
        norm = 0.5 * a**2 * (J0a**2 + J1a**2) + w * J0a**2
        c = -B0 * a * J1a / k / norm
        if nsteps is None:
            decay = np.exp(-eta * k**2 * t)
        else:
            decay = (1.0 + eta * k**2 * t / nsteps) ** -nsteps
        b += c * j0(k * r) * decay
    return b


def make_input():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nr", type=int, default=64, help="Number of cells in r")
    parser.add_argument("--eta", type=float, default=0.02, help="Magnetic diffusivity")
    parser.add_argument("--tlim", type=float, default=1.0, help="Final time")
    parser.add_argument("--poloidal", action="store_true", help="Poloidal field")
    parser.add_argument("--soak", action="store_true", help="Field soaking into a core")
    parser.add_argument(
        "--contrast", type=float, default=1.0e3, help="Vacuum to core diffusivity ratio"
    )
    parser.add_argument(
        "--nsteps", type=int, default=50, help="Number of steps (with --soak)"
    )
    parser.add_argument(
        "--implicit", action="store_true", help="Backward Euler resistive step"
    )
    args = parser.parse_args()
    if args.soak:
        args.implicit = True

    riot.input("riot", problem="region_pgen")

    riot.input("parthenon/job", problem_id="resistive_rz")

    riot.input("parthenon/output0", file_type="hst", dt=0.02)

    riot.input(
        "parthenon/output1",
        variables=["c.c.bulk.velocity", "c.c.bulk.bfield", "c.c.bulk.divb"],
        file_type="hdf5",
        dt=args.tlim,
    )

    time = dict(nlim=-1, tlim=args.tlim, integrator="rk2", ncycle_out=100)
    if args.soak:
        time.update(dt_ceil=args.tlim / args.nsteps)
    riot.input("parthenon/time", **time)

    riot.input(
        "parthenon/mesh",
        nghost=4,
        nx1=args.nr,
        x1min=0.0,
        x1max=RMAX,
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

    riot.input(
        "physics", hydro=True, mhd=True, generalized_ohm=True, fixed_fluid=args.soak
    )

    riot.input("hydro", recon="plm", cfl=0.4)
    resistivity = dict(eta=args.eta, mode="implicit" if args.implicit else "explicit")
    if args.soak:
        resistivity.update(model="power_law", rho0=1.0, exponent=1.0)
    riot.input("generalized_ohm", **resistivity)
    if args.soak:
        riot.input("generalized_ohm/solver_params", residual_tolerance=1.0e-12)
        riot.input("resistive_rz_soak/params", contrast=args.contrast)

    name = "resistive_rz_poloidal" if args.poloidal else "resistive_rz"
    if args.soak:
        name = "resistive_rz_soak"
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


class resistive_rz_soak(resistive_rz_gas):
    def c_m_rho_0(self, pos, rho):
        rho[:] = np.where(pos[:, self.x] < A_CORE, 1.0, 1.0 / self.contrast)

    def f_b_bfield(self, pos, b):
        b[:, :] = 0.0
        b[:, self.z] = np.where(pos[:, self.x] < A_CORE, 0.0, B0)


if __name__ == "__main__":
    # Imported here so the regression test can import the analytic solution above
    # without loading singularity_eos
    import riot

    make_input()
    riot.input.generate_input()
