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
# Nonlinear electron heat wave: the planar Zel'dovich (Barenblatt-Pattle) solution of
#   T_t = (T^n T_x)_x,
# the electron conduction of the power_law model, kappa = (T / T0)^n with T0 = 1, at
# rho c_ve = 1. From an instantaneous planar source, the wave is
#   T = T_c (1 - x^2 / x_f^2)^(1 / n),  T_c^n = n x_f^2 / (2 (n + 2) t),
# with the front x_f growing as t^(1 / (n + 2)) at constant energy. The wave starts at
# x_f = --xf0 with T_c = 1, at t0 = n xf0^2 / (2 (n + 2)), over a cold background --tfloor,
# held at rest, and runs until x_f has grown by --growth, in --nsteps equal steps.
# The conduction is the electron conduction of the generalized Ohm's law, without the
# resistivity or MHD. --iterations sets generalized_ohm/electron_conduction_iterations, 1
# for the linearized step, --newton generalized_ohm/electron_conduction_newton, --tol and
# --rtol its tolerances on the change and the residual, and --flux_limit F the heat flux
# limiter, which bounds the flux by F T^(3/2). --model constant takes kappa = 1 instead,
# and --ionization the linearized electron conduction of the ionization package, with the
# constant kappa. --cosine replaces the wave by the decay of T = 1 + A cos(pi x) at kappa
# = 1, A (1 + pi^2 dt)^(-n) after n backward Euler steps of the continuous operator, over
# --tlim. --smr X refines |x| < X once, with blocks of an eighth of the mesh.

import argparse
import numpy as np

N = 2.5
# Amplitude of the cosine
AMPLITUDE = 0.1


def start_time(xf0, n=N):
    """Time of the wave with front xf0 and T_c = 1"""
    return n * xf0**2 / (2.0 * (n + 2.0))


def solution(x, t, xf0, tfloor, n=N):
    """The wave at time t (from the source), above the floor"""
    xf = xf0 * (t / start_time(xf0, n)) ** (1.0 / (n + 2.0))
    tc = (n * xf**2 / (2.0 * (n + 2.0) * t)) ** (1.0 / n)
    return np.maximum(tc * np.maximum(1.0 - (x / xf) ** 2, 0.0) ** (1.0 / n), tfloor)


def cosine_solution(x, t, dt):
    """The cosine after the steps of dt to t, of the continuous operator"""
    return 1.0 + AMPLITUDE * np.cos(np.pi * x) * (1.0 + np.pi**2 * dt) ** (
        -round(t / dt)
    )


def free_streaming_scale():
    """n_e k_B sqrt(k_B / m_e) of the fully ionized hydrogen at rho = 1, in the units
    of Riot, so the flux limiter f = F / free_streaming_scale() bounds the heat flux by
    F T^(3/2)"""
    amu, kb, me = 1.66054e-24, 1.3807e-16, 9.10938e-28
    return kb * np.sqrt(kb / me) / amu


def make_input():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nx", type=int, default=128, help="Cells on [-1, 1]")
    parser.add_argument("--xf0", type=float, default=0.3, help="Initial front")
    parser.add_argument("--growth", type=float, default=2.0, help="Front growth")
    parser.add_argument("--tfloor", type=float, default=1.0e-3, help="Background T")
    parser.add_argument("--nsteps", type=int, default=10, help="Number of steps")
    parser.add_argument("--iterations", type=int, default=20, help="Nonlinear iters")
    parser.add_argument(
        "--model", choices=["power_law", "constant"], default="power_law"
    )
    parser.add_argument(
        "--ionization", action="store_true", help="Ionization package conduction"
    )
    parser.add_argument("--tol", type=float, default=1.0e-8, help="Nonlinear tolerance")
    parser.add_argument("--rtol", type=float, default=0.0, help="Residual tolerance")
    parser.add_argument("--newton", action="store_true", help="Newton Jacobian")
    parser.add_argument(
        "--flux_limit", type=float, default=0.0, help="Flux bound F, 0 for none"
    )
    parser.add_argument("--cosine", action="store_true", help="Decay of a cosine")
    parser.add_argument("--tlim", type=float, default=0.05, help="End of the cosine")
    parser.add_argument("--smr", type=float, default=0.0, help="Refine |x| < X")
    args = parser.parse_args()

    t0 = start_time(args.xf0)
    tlim = args.tlim if args.cosine else t0 * (args.growth ** (N + 2.0) - 1.0)
    model = "constant" if args.cosine else args.model

    riot.input("riot", problem="region_pgen")
    riot.input("parthenon/job", problem_id="heat_wave")
    riot.input("parthenon/output0", file_type="hst", dt=-1, dn=1)
    riot.input(
        "parthenon/output1",
        variables=[
            "c.c.bulk.electron_temperature",
            "c.c.bulk.electron_internal_energy",
            "c.c.bulk.total_material_energy",
            "c.c.bulk.electron_number_density",
        ],
        file_type="hdf5",
        dt=tlim,
    )
    riot.input(
        "parthenon/time",
        nlim=-1,
        tlim=tlim,
        integrator="rk2",
        ncycle_out=100,
        dt_force=tlim / args.nsteps,
    )

    smr = {}
    if args.smr > 0.0:
        smr = dict(refinement="static", numlevel=2)
        riot.input(
            "parthenon/static_refinement0", x1min=-args.smr, x1max=args.smr, level=1
        )
    riot.input(
        "parthenon/mesh",
        nghost=2,
        multigrid=True,
        **smr,
        nx1=args.nx,
        x1min=-1.0,
        x1max=1.0,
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
    nblock = args.nx // 8 if args.smr > 0.0 else args.nx // 2
    riot.input("parthenon/meshblock", nx1=nblock, nx2=1, nx3=1)

    riot.input("material0", eos="eos", electron_eos="eos")
    riot.input(
        "eos",
        eos_type="IdealGas",
        Gamma=5.0 / 3.0,
        Cv=1.0,
        mean_atomic_mass=1,
        mean_atomic_number=1,
    )

    riot.input(
        "physics",
        hydro=True,
        ionization=True,
        fixed_fluid=True,
        generalized_ohm=not args.ionization,
    )
    riot.input("hydro", recon="plm", cfl=0.8)
    solver_params = dict(
        residual_tolerance=1.0e-12,
        max_coarsenings=10000,
        precondition=True,
        max_iterations=200,
        smoother="SRJ2",
        print_per_step=False,
    )
    riot.input(
        "ionization",
        root_tol=1.0e-20,
        fully_ionized=True,
        electron_ion_coupling=False,
        electron_thermal_conduction=args.ionization,
        electron_conductivity_model="constant",
        electron_conductivity=1.0,
        # Only the forced step
        fractional_change_scale=1.0e10,
    )
    if args.ionization:
        riot.input("ionization/linear_solver_params", **solver_params)
    else:
        riot.input(
            "generalized_ohm",
            resistivity=False,
            electron_conduction=True,
            electron_conductivity_model=model,
            electron_conductivity=1.0,
            electron_conductivity_temperature=1.0,
            electron_conductivity_exponent=N,
            electron_conduction_iterations=args.iterations,
            electron_conduction_tolerance=args.tol,
            electron_conduction_residual_tolerance=args.rtol,
            electron_conduction_newton=args.newton,
            electron_flux_limiter=args.flux_limit / free_streaming_scale(),
            fractional_change_scale=1.0e10,
        )
        riot.input("generalized_ohm/conduction_solver_params", **solver_params)

    riot.input("regions", file=__file__, name="heat_wave")
    riot.input(
        "region0", name="heat_wave", mask_type="background", matid=0, file=__file__
    )
    riot.input(
        "heat_wave/params",
        t0=t0,
        xf0=args.xf0,
        tfloor=args.tfloor,
        cosine=args.cosine,
    )


class heat_wave:
    def c_m_rho_0(self, pos, rho):
        rho[:] = 1.0

    def c_m_temperature_0(self, pos, temp):
        temp[:] = 1.0

    def c_c_bulk_electron_temperature(self, pos, temp):
        if self.cosine:
            temp[:] = cosine_solution(pos[:, self.x], 0.0, 1.0)
        else:
            temp[:] = solution(pos[:, self.x], self.t0, self.xf0, self.tfloor)

    def c_c_bulk_velocity(self, pos, vel):
        vel[:] = 0.0


if __name__ == "__main__":
    # Imported here so the regression test can import the solution above without loading
    # singularity_eos
    import riot

    make_input()
    riot.input.generate_input()
