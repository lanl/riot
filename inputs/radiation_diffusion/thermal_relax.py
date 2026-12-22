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

# Radiation diffusion version of radiation_transport/thermal_relax: thermal relaxation of
# matter and radiation in a uniform, periodic medium with constant gray absorption
# opacities, c = a = 1, starting from no radiation.  With --nmat 2 the materials start
# at different temperatures; the closure (default PTE) is set on the command line.

import argparse
import riot

# (Gamma, Cv, kappa_a, volume fraction, rho, temperature)
MATERIALS = {
    1: [(5.0 / 3.0, 1.0, 1.0, 1.0, 1.0, 1.0)],
    2: [
        (5.0 / 3.0, 1.0, 1.0, 0.5, 1.0, 1.5),
        (1.4, 0.5, 5.0, 0.5, 2.0, 0.5),
    ],
}


def make_input():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nmat", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    mats = MATERIALS[args.nmat]

    riot.input("riot", problem="region_pgen", trap_fpes=False)
    riot.input("parthenon/job", problem_id="thermal_relax")

    riot.input(
        "parthenon/output1",
        variables=[
            "rmg.Egroup",
            "c.c.bulk.temperature",
            "c.c.bulk.total_energy",
            "c.c.bulk.momentum",
            "c.c.mat.volume_fraction",
            "c.c.mat.rho",
            "c.c.mat.total_material_energy",
            "c.m.temperature",
        ],
        file_type="hdf5",
        dt=0.1,
    )

    riot.input(
        "parthenon/time",
        nlim=-1,
        tlim=10.0,
        integrator="rk2",
        ncycle_out=100,
        dt_force=0.01,
    )

    riot.input(
        "parthenon/mesh",
        multigrid=True,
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
    for m, (g, cv, kappa, _, _, _) in enumerate(mats):
        riot.input(
            f"material{m}",
            eos_type="IdealGas",
            Gamma=g,
            Cv=cv,
            opac_a="constant",
            kappa_a=kappa,
        )

    state = {}
    for m, (_, _, _, a, rho, T) in enumerate(mats):
        state[f"c_c_mat_volume_fraction_{m}"] = a
        state[f"c_m_rho_{m}"] = rho
        state[f"c_m_temperature_{m}"] = T
    riot.input("region0", mask_type="background", matid=list(range(len(mats))), **state)

    riot.input(
        "physics",
        hydro=True,
        multigroup_diffusion=True,
        fixed_fluid=True,
        sparse_physics=False,
    )
    riot.input("hydro", temp_floor=1.0e-10)

    riot.input(
        "diffusion",
        initialization="zero",
        update_temperature=True,
        boundary_condition="zero_flux",
        a_radiation=1.0,
        c_light=1.0,
        nriter=100,
        nr_tolerance=1.0e-16,
    )
    riot.input(
        "diffusion/linear_solver_params",
        relative_residual_tolerance=1.0e-12,
        absolute_residual_tolerance=1.0e-30,
        volume_weight=True,
        precondition=True,
        preconditioner="Multigrid",
        max_iterations=1000,
        presmoother="SRJ1",
        postsmoother="SRJ2",
    )


if __name__ == "__main__":
    make_input()
    riot.input.generate_input()
