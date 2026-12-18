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
# SN radiation transport with MHD: a Marshak wave driven by a radiating wall at x = 0
# into a cold, fixed medium (as in radiation_transport/marshak.py), threaded by a uniform
# transverse field --b0 along y. The field is passive, so the temperature should match
# the run without a field, while B^2/2 is part of the total energy that the radiation
# heats.

import argparse
import riot

Tbound = 1.16045e7  # drive temperature [K] (~1 keV)
Tbackground = 1.16045e2  # cold initial temperature [K]
rho = 3.0  # density [g/cm^3]


def make_input():
    parser = argparse.ArgumentParser()
    parser.add_argument("--b0", type=float, default=0.0, help="Uniform field along y")
    parser.add_argument("--nx", type=int, default=64, help="Number of cells")
    parser.add_argument("--tlim", type=float, default=1.0e-3, help="Final time")
    parser.add_argument(
        "--explicit", action="store_true", help="Explicit SN instead of Jacobi"
    )
    args = parser.parse_args()

    riot.input("riot", problem="region_pgen")

    riot.input("parthenon/job", problem_id="rad_transport_mhd")

    riot.input(
        "parthenon/output1",
        variables=[
            "c.c.bulk.temperature",
            "c.c.bulk.internal_energy",
            "c.c.bulk.bfield",
            "c.c.bulk.divb",
        ],
        file_type="hdf5",
        dt=args.tlim,
    )

    riot.input(
        "parthenon/time",
        nlim=-1,
        tlim=args.tlim,
        integrator="rk1",
        ncycle_out=100,
        dt_init=1.0e-9,
    )

    riot.input(
        "parthenon/mesh",
        nghost=4,
        nx1=args.nx,
        x1min=0.0,
        x1max=10.0,
        ix1_bc="outflow",
        ox1_bc="outflow",
        nx2=1,
        x2min=-0.5,
        x2max=0.5,
        ix2_bc="periodic",
        ox2_bc="periodic",
        nx3=1,
        x3min=-0.5,
        x3max=0.5,
        ix3_bc="periodic",
        ox3_bc="periodic",
    )

    riot.input("parthenon/meshblock", nx1=args.nx // 4, nx2=1, nx3=1)

    riot.input("materials", sparse_init=False, sparse_dealloc=False)

    riot.input(
        "material0",
        eos_type="IdealGas",
        Gamma=1.5,
        Cv=8.61733e10,
        opac_a="powerlaw",
        kappa0_a=1.56272e22,
        kappa_Tpower_a=-3.0,
        kappa_Rhopower_a=0.0,
    )

    riot.input(
        "physics",
        hydro=True,
        mhd=True,
        radiation_transport=True,
        fixed_fluid=True,
    )

    riot.input("hydro", cfl=0.8)

    riot.input(
        "radiation_transport",
        do_explicit=args.explicit,
        do_jacobi=not args.explicit,
        nlevel=1,
        beta=5.0,
        coupling=True,
        affect_fluid=True,
        troot_tol=1.0e-6,
    )
    if args.explicit:
        riot.input("radiation_transport/explicit", dt_ratio_hyperbolic=1.0e3)
    else:
        riot.input(
            "radiation_transport/jacobi",
            err_thr_global=1.0e-4,
            niter_limit=200,
            dt_ratio_hyperbolic=1.0e4,
        )
    riot.input("radiation_transport/bc", ix1_bc="drive")
    riot.input("radiation_transport/drive", trad_bc=Tbound)
    riot.input("radiation_transport/init", initialization="thermal")

    riot.input("regions", file=__file__, name="rad_transport_mhd")
    riot.input(
        "region0",
        mask_type="background",
        matid=0,
        c_m_rho=rho,
        c_m_temperature=Tbackground,
    )
    riot.input("rad_transport_mhd/params", b0=args.b0)


class rad_transport_mhd:
    def f_b_bfield(self, pos, b):
        b[:, :] = 0.0
        b[:, 1] = self.b0


if __name__ == "__main__":
    make_input()
    riot.input.generate_input()
