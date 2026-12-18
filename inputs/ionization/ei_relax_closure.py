#!/usr/bin/env python3
# ========================================================================================
#  (C) (or copyright) 2026. Triad National Security, LLC. All rights reserved.
#
#  This program was produced under U.S. Government contract 89233218CNA000001 for Los
#  Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
#  for the U.S. Department of Energy/National Nuclear Security Administration. All rights
#  in the program are reserved by Triad National Security, LLC, and the U.S. Department
#  of Energy/National Nuclear Security Administration. The Government is granted for
#  itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
#  license in this material to reproduce, prepare derivative works, distribute copies to
#  the public, perform publicly and display publicly, and to permit others to do so.
# ========================================================================================
# This file was made in part with generative AI.

# Electron-ion temperature relaxation in a uniform, periodic, fully ionized medium.  The
# ions of every material exchange heat with the common electrons; with --nmat 2 the ion
# temperatures start apart (deuterium and carbon), and the closure (default PTE) is set
# on the command line.

import argparse
import riot

KBEV = 8.617333262e-5  # eV/K
KB = 1.3807e-16  # erg/K
AMU = 1.66054e-24  # g

# (A, Z, volume fraction, rho, ion temperature [eV])
MATERIALS = {
    1: [(2.0, 1.0, 1.0, 0.5, 2000.0)],
    2: [(2.0, 1.0, 0.5, 0.5, 2000.0), (12.0, 6.0, 0.5, 2.0, 500.0)],
}
TE0 = 1000.0  # eV


def make_input():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nmat", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    mats = MATERIALS[args.nmat]

    riot.input("riot", problem="region_pgen", trap_fpes=False)
    riot.input("parthenon/job", problem_id="ei_relax_closure")

    riot.input(
        "parthenon/output1",
        variables=[
            "c.c.bulk.electron_temperature",
            "c.c.bulk.electron_internal_energy",
            "c.c.bulk.temperature",
            "c.c.bulk.total_energy",
            "c.c.bulk.momentum",
            "c.c.mat.volume_fraction",
            "c.c.mat.rho",
            "c.c.mat.total_material_energy",
            "c.c.mat.ionization_zbar",
            "c.m.temperature",
        ],
        file_type="hdf5",
        dt=1.0e-12,
    )

    riot.input(
        "parthenon/time",
        nlim=-1,
        tlim=1.0e-10,
        integrator="rk2",
        ncycle_out=100,
        dt_force=1.0e-13,
    )

    riot.input(
        "parthenon/mesh",
        nghost=2,
        nx1=4,
        x1min=-0.5,
        x1max=0.5,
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

    riot.input("materials", sparse_dealloc=False)
    for m, (A, Z, _, _, _) in enumerate(mats):
        riot.input(f"material{m}", eos=f"eos{m}", electron_eos=f"eos{m}")
        riot.input(
            f"eos{m}",
            eos_type="IdealGas",
            zsplit=True,
            Gamma=5.0 / 3.0,
            Cv=1.5 * KB * (1.0 + Z) / (A * AMU),
            mean_atomic_mass=A,
            mean_atomic_number=Z,
        )

    state = {"c_c_bulk_electron_temperature": TE0 / KBEV}
    for m, (_, _, a, rho, T) in enumerate(mats):
        state[f"c_c_mat_volume_fraction_{m}"] = a
        state[f"c_m_rho_{m}"] = rho
        state[f"c_m_temperature_{m}"] = T / KBEV
    riot.input("region0", mask_type="background", matid=list(range(len(mats))), **state)

    riot.input(
        "physics",
        hydro=True,
        ionization=True,
        fixed_fluid=True,
        sparse_physics=False,
    )
    riot.input(
        "ionization",
        root_tol=1.0e-14,
        fully_ionized=True,
        electron_ion_coupling=True,
        electron_ion_coupling_model="constant",
        tau_ei=2.0e-11,
        coulomb_logarithm="brysk",
    )


if __name__ == "__main__":
    make_input()
    riot.input.generate_input()
