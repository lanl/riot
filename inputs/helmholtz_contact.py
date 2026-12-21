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

# Helmholtz EOS + hydro coupling: a contact discontinuity in pressure equilibrium is
# advected at uniform velocity through a periodic 1D box for one crossing time. The exact
# solution is a pure translation; pressure and velocity stay uniform. Single material
# (CGS). Two variants (--composition):
#   uniform: density step, fixed composition (C-12).
#   jump:    uniform density, composition step He-4 (background) / C-12 (slab), tracked
#            as isotopes. The material default composition is deliberately C-12, so the
#            background only starts in pressure equilibrium if the pgen uses the per-cell
#            isotope composition.

import argparse
from pathlib import Path
import riot

ifile_dir = Path(__file__).resolve().parent
helm_table = (
    ifile_dir.parent / "external/singularity-eos/data/helmholtz/helm_table.dat"
).resolve()

L = 1.0  # box length [cm]
rho0 = 1.0  # background density [g/cm^3]
rho1 = 1.5  # slab density [g/cm^3]
P0 = 1.0e16  # uniform pressure [dyn/cm^2], electron-dominated at T ~ 1e8 K
v0 = 1.0e8  # uniform advection velocity [cm/s]
tlim = L / v0  # one crossing


def make_input(composition, filename):
    jump = composition == "jump"
    riot.input("riot", problem="region_pgen")
    riot.input("parthenon/job", problem_id="helmholtz_contact_" + composition)

    variables = [
        "c.c.bulk.rho",
        "c.c.bulk.velocity",
        "c.c.bulk.pressure",
        "c.c.bulk.temperature",
    ]
    if jump:
        variables.append("c.c.mat.iso")
    riot.input(
        "parthenon/output1",
        variables=variables,
        file_type="hdf5",
        dt=tlim / 4,
    )

    riot.input(
        "parthenon/time",
        nlim=-1,
        tlim=tlim,
        integrator="rk2",
        ncycle_out=100,
    )

    riot.input(
        "parthenon/mesh",
        nghost=2,
        nx1=64,
        x1min=0.0,
        x1max=L,
        ix1_bc="periodic",
        ox1_bc="periodic",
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

    riot.input("parthenon/meshblock", nx1=64, nx2=1, nx3=1)

    material = dict(
        eos_type="Helmholtz",
        filename=str(filename),
        mean_atomic_mass=12.0,
        mean_atomic_number=6.0,
    )
    if jump:
        # He-4 and C-12; A and Z from the ZAID (no isotope data file needed)
        material.update(
            isotope0=2004, isotope1=6012, isotope0_mfrac=1.0, isotope1_mfrac=0.0
        )
    riot.input("material0", **material)

    riot.input("physics", hydro=True, sparse_physics=False)
    riot.input("hydro", recon="plm", cfl=0.8)

    riot.input(
        "region0",
        name="background",
        mask_type="background",
        matid=0,
        c_m_rho=rho0,
        c_m_pressure=P0,
        c_c_bulk_velocity=[v0, 0.0, 0.0],
        **(dict(c_m_iso=[1.0, 0.0]) if jump else {}),
    )

    riot.input(
        "region1",
        name="slab",
        mask_type="inside_rectangle",
        x0=0.25 * L,
        x1=0.75 * L,
        matid=0,
        c_m_rho=rho0 if jump else rho1,
        c_m_pressure=P0,
        c_c_bulk_velocity=[v0, 0.0, 0.0],
        **(dict(c_m_iso=[0.0, 1.0]) if jump else {}),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--composition", choices=["uniform", "jump"], default="uniform")
    parser.add_argument("--filename", default=helm_table)
    args = parser.parse_args()
    make_input(args.composition, args.filename)
    riot.input.generate_input()
