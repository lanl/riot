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
# A magnetized hot spot: a hot, overpressured cylinder of fully ionized hydrogen in a
# cooler background, threaded by the uniform field B0 x (Riot units, B_gauss / sqrt(4
# pi)), in CGS units on the periodic square of side --length centered on the spot. The
# spot is a smoothed top hat of radius --radius and edge width --width,
#   S(r) = (1 - tanh((r - radius) / width)) / 2,
#   T = --temp (1 + (--contrast - 1) S),  rho = --rho (1 + (1 / --compression - 1) S),
# with T_e = T_i, so the spot is hotter by --contrast, less dense by --compression and
# overpressured by contrast / compression. The defaults are n_e = 2e19 cm^-3 throughout,
# T_e = 200 eV in the spot and 25 eV outside, and B0 = 9.9 T, so the Hall parameter is
# about 10 in the spot and 0.7 outside. The spot expands in full MHD, with the implicit
# resistivity and electron conduction of the generalized Ohm's law and the electron-ion
# coupling of the ionization package. --variant sets the transport:
#   iso:       spitzer resistivity and spitzer electron conduction, both isotropic.
#   kappa:     braginskii (anisotropic) electron conduction, spitzer resistivity.
#   kappa_eta: braginskii electron conduction and braginskii resistivity.
#   nernst:    kappa_eta with the Nernst effect, which carries B down grad T_e.
# With --numlevel > 1 the mesh refines on the gradients of T_e and rho. --nout sets the
# number of hdf5 outputs.

import argparse
import numpy as np

VARIANTS = ["iso", "kappa", "kappa_eta", "nernst"]


def spot_shape(r, radius, width):
    """Smoothed top hat S of the spot at the radii r"""
    return 0.5 * (1.0 - np.tanh((r - radius) / width))


def make_input():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=VARIANTS, default="nernst")
    parser.add_argument("--nx", type=int, default=128, help="Root cells along x and y")
    parser.add_argument("--nblock", type=int, default=16, help="Meshblock size")
    parser.add_argument("--numlevel", type=int, default=3, help="Refinement levels")
    parser.add_argument("--refine_tol", type=float, default=0.05, help="Refine above")
    parser.add_argument(
        "--derefine_tol", type=float, default=0.01, help="Derefine below"
    )
    parser.add_argument("--length", type=float, default=0.2, help="Side of the square")
    parser.add_argument("--radius", type=float, default=0.02, help="Spot radius")
    parser.add_argument("--width", type=float, default=0.004, help="Spot edge width")
    parser.add_argument("--b0", type=float, default=2.8e4, help="Field B0")
    parser.add_argument("--rho", type=float, default=3.32e-5, help="Background density")
    parser.add_argument("--temp", type=float, default=2.9e5, help="Background T (K)")
    parser.add_argument("--contrast", type=float, default=8.0, help="T_spot / T")
    parser.add_argument("--compression", type=float, default=1.0, help="rho / rho_spot")
    parser.add_argument("--tlim", type=float, default=2.4e-9, help="Final time")
    parser.add_argument("--nout", type=int, default=12, help="Number of hdf5 outputs")
    parser.add_argument(
        "--no_coupling", action="store_true", help="No electron-ion coupling"
    )
    args = parser.parse_args()
    braginskii_kappa = args.variant != "iso"
    braginskii_eta = args.variant in ["kappa_eta", "nernst"]

    riot.input("riot", problem="region_pgen")
    riot.input("parthenon/job", problem_id="hot_spot")
    riot.input("parthenon/output0", file_type="hst", dt=args.tlim / 200)
    riot.input(
        "parthenon/output1",
        variables=[
            "c.c.bulk.rho",
            "c.c.bulk.velocity",
            "c.c.bulk.pressure",
            "c.c.bulk.bfield",
            "c.c.bulk.divb",
            "c.c.bulk.total_material_energy",
            "c.c.bulk.electron_temperature",
            "c.c.bulk.temperature",
            "c.c.bulk.electron_number_density",
            "c.c.bulk.Deta",
            "gol.Dcell",
        ]
        + (["gol.Daniso"] if braginskii_kappa else [])
        + (["c.c.bulk.Deta_aniso"] if braginskii_eta else []),
        file_type="hdf5",
        dt=args.tlim / args.nout,
    )
    riot.input(
        "parthenon/time", nlim=-1, tlim=args.tlim, integrator="rk2", ncycle_out=100
    )

    mesh = dict(nghost=4, multigrid=True)
    for d, n in enumerate([args.nx, args.nx, 1]):
        x = "x" + str(d + 1)
        mesh["n" + x] = n
        mesh[x + "min"] = -0.5 * args.length if d < 2 else -0.5 * args.length / args.nx
        mesh[x + "max"] = 0.5 * args.length if d < 2 else 0.5 * args.length / args.nx
        mesh["i" + x + "_bc"] = "periodic"
        mesh["o" + x + "_bc"] = "periodic"
    if args.numlevel > 1:
        mesh.update(refinement="adaptive", numlevel=args.numlevel, derefine_count=10)
    riot.input("parthenon/mesh", **mesh)
    riot.input("parthenon/meshblock", nx1=args.nblock, nx2=args.nblock, nx3=1)
    if args.numlevel > 1:
        for n, field in enumerate(["c.c.bulk.electron_temperature", "c.c.bulk.rho"]):
            riot.input(
                "parthenon/refinement" + str(n),
                method="derivative_order_1",
                field=field,
                refine_tol=args.refine_tol,
                derefine_tol=args.derefine_tol,
            )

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
        electron_ion_coupling=not args.no_coupling,
        electron_ion_coupling_model="landau_spitzer",
    )

    riot.input(
        "physics",
        hydro=True,
        mhd=True,
        generalized_ohm=True,
        ionization=True,
    )
    riot.input("hydro", recon="plm", cfl=0.4)
    riot.input(
        "generalized_ohm",
        mode="implicit",
        model="braginskii" if braginskii_eta else "spitzer",
        eta=1.0,
        nernst=args.variant == "nernst",
        electron_conduction=True,
        electron_conductivity_model="braginskii" if braginskii_kappa else "spitzer",
        # The final update conserves energy whatever the tolerance
        electron_conduction_tolerance=1.0e-6,
    )
    riot.input("generalized_ohm/solver_params", residual_tolerance=1.0e-10)
    riot.input(
        "generalized_ohm/conduction_solver_params",
        residual_tolerance=1.0e-10,
        max_iterations=200,
        print_per_step=False,
    )

    riot.input("regions", file=__file__, name="hot_spot")
    riot.input(
        "region0",
        name="hot_spot",
        mask_type="background",
        matid=0,
        file=__file__,
    )
    riot.input(
        "hot_spot/params",
        radius=args.radius,
        width=args.width,
        rho=args.rho,
        temp=args.temp,
        contrast=args.contrast,
        compression=args.compression,
        b0=args.b0,
    )


class hot_spot:
    def shape(self, pos):
        r = np.hypot(pos[:, self.x], pos[:, self.y])
        return spot_shape(r, self.radius, self.width)

    def c_m_rho_0(self, pos, rho):
        rho[:] = self.rho * (1.0 + (1.0 / self.compression - 1.0) * self.shape(pos))

    def c_m_temperature_0(self, pos, temp):
        temp[:] = self.temp * (1.0 + (self.contrast - 1.0) * self.shape(pos))

    def c_c_bulk_electron_temperature(self, pos, temp):
        temp[:] = self.temp * (1.0 + (self.contrast - 1.0) * self.shape(pos))

    def c_c_bulk_velocity(self, pos, vel):
        vel[:] = 0.0

    def f_b_bfield(self, pos, b):
        b[:] = 0.0
        b[:, self.x] = self.b0


if __name__ == "__main__":
    # Imported here so that the spot shape above can be imported without loading
    # singularity_eos
    import riot

    make_input()
    riot.input.generate_input()
