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
# The thermoelectric coupling of the generalized Ohm's law, the Seebeck EMF -chi k_B beta
# . grad T_e in the field solve and the Peltier heat flux -chi k_B T_e beta . J in the
# electron conduction, with the braginskii resistivity and conductivity. The plasma is
# fully ionized hydrogen in CGS units (density --rho, temperature --temp) on the periodic
# unit square, held at rest without the electron-ion coupling, in the field
#   B = B0 x + b1 sin(2 pi x) z
# (Riot units, B_gauss / sqrt(4 pi)), with T_e = T (1 + --amp shape), where --case sets
# the shape:
#   seebeck: shape = sin(k . x), k = 2 pi (1, 1). With bhat = x, the curl of the Seebeck
#            EMF generates B_z at the rate chi k_B (beta_par - beta_perp) d_xy T_e.
#   peltier: shape = sin(2 pi y), across the current J = -2 pi b1 cos(2 pi x) y of the
#            B_z mode. The Seebeck EMF is curl free, and its work J . E_s on the electrons
#            and the Peltier heating cancel up to the Thomson heat chi k_B T_e div(beta
#            J), which vanishes for uniform beta, so for B0 = 0 and a small b1.
# --eta scales the magnetic diffusivity, and --no_thermoelectric turns the coupling off.

import argparse
import numpy as np

SHAPES = {
    "seebeck": lambda x, y: np.sin(2.0 * np.pi * (x + y)),
    "peltier": lambda x, y: np.sin(2.0 * np.pi * y),
}


def make_input():
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=list(SHAPES), default="seebeck")
    parser.add_argument("--nx", type=int, default=32, help="Cells along x and y")
    parser.add_argument("--nblock", type=int, default=16, help="Meshblock size")
    parser.add_argument("--b0", type=float, default=1.5e4, help="Uniform field B0")
    parser.add_argument("--b1", type=float, default=0.0, help="B_z mode b1")
    parser.add_argument("--rho", type=float, default=1.0e-3, help="Gas density")
    parser.add_argument("--temp", type=float, default=1.0e7, help="Temperature (K)")
    parser.add_argument("--amp", type=float, default=1.0e-4, help="T_e mode amplitude")
    parser.add_argument("--eta", type=float, default=1.0, help="Diffusivity multiplier")
    parser.add_argument("--tlim", type=float, default=2.0e-9, help="Final time")
    parser.add_argument("--nsteps", type=int, default=10, help="Number of steps")
    parser.add_argument(
        "--no_thermoelectric", action="store_true", help="Without the coupling"
    )
    args = parser.parse_args()

    riot.input("riot", problem="region_pgen")
    riot.input("parthenon/job", problem_id="thermoelectric")
    riot.input("parthenon/output0", file_type="hst", dt=-1, dn=1)
    thermo = [] if args.no_thermoelectric else ["c.c.bulk.thermoelectric_perp"]
    riot.input(
        "parthenon/output1",
        variables=[
            "c.c.bulk.bfield",
            "c.c.bulk.electron_temperature",
            "c.c.bulk.electron_internal_energy",
            "c.c.bulk.internal_energy",
            "c.c.bulk.total_material_energy",
        ]
        + thermo
        + [v.replace("perp", "aniso") for v in thermo],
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
        thermoelectric=not args.no_thermoelectric,
        electron_conduction=True,
        electron_conductivity_model="braginskii",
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

    riot.input("regions", file=__file__, name="thermoelectric")
    riot.input(
        "region0",
        name="thermoelectric",
        mask_type="background",
        matid=0,
        file=__file__,
    )
    riot.input(
        "thermoelectric/params",
        case=args.case,
        rho=args.rho,
        temp=args.temp,
        amp=args.amp,
        b0=args.b0,
        b1=args.b1,
    )


class thermoelectric:
    def c_m_rho_0(self, pos, rho):
        rho[:] = self.rho

    def c_m_temperature_0(self, pos, temp):
        temp[:] = self.temp

    def c_c_bulk_electron_temperature(self, pos, temp):
        shape = SHAPES[self.case](pos[:, self.x], pos[:, self.y])
        temp[:] = self.temp * (1.0 + self.amp * shape)

    def c_c_bulk_velocity(self, pos, vel):
        vel[:] = 0.0

    def f_b_bfield(self, pos, b):
        # Sampled at the face centers, so the discrete divergence vanishes
        b[:, self.x] = self.b0
        b[:, self.y] = 0.0
        b[:, self.z] = self.b1 * np.sin(2.0 * np.pi * pos[:, self.x])


if __name__ == "__main__":
    # Imported here so the regression test can import the shapes above without loading
    # singularity_eos
    import riot

    make_input()
    riot.input.generate_input()
