# ========================================================================================
# (C) (or copyright) 2026-2026. Triad National Security, LLC. All rights reserved.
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

import logging

import h5py
import numpy as np

import scripts.utils.riot as riot

logger = logging.getLogger("riot" + __name__[7:])
nranks = 2
problem_id = "laser_nodal_density"
input_id = "laser_nodal_density"


def run(**kwargs):
    riot.generate(input_id + ".py")
    riot.mpirun(nranks, input_id + ".rin", [])


def _interface_lines(x, y, ne, levels, interface_x):
    coarse_lines = []
    fine_lines = []
    for block in range(len(levels)):
        x_indices = np.flatnonzero(np.isclose(x[block], interface_x))
        if len(x_indices) == 0:
            continue
        line = (y[block], ne[block, 0, :, x_indices[0]])
        (coarse_lines if levels[block] == 0 else fine_lines).append(line)
    return coarse_lines, fine_lines


def analyze():
    filename = f"build/src/{problem_id}.out1.final.phdf"
    with h5py.File(filename, "r") as data:
        ne = data["n.electron_number_density"][:]
        x = data["Locations/x"][:]
        y = data["Locations/y"][:]
        levels = data["Levels"][:]

    passed = True
    scale = np.max(np.abs(ne))
    coordinate_values = {}
    for block in range(len(levels)):
        for j, y_node in enumerate(y[block]):
            for i, x_node in enumerate(x[block]):
                key = (round(float(x_node), 14), round(float(y_node), 14))
                coordinate_values.setdefault(key, []).append(ne[block, 0, j, i])

    duplicate_error = max(
        np.ptp(values) for values in coordinate_values.values() if len(values) > 1
    )
    if duplicate_error > 5.0e-13 * scale:
        logger.warning("Shared nodal density mismatch: %g", duplicate_error / scale)
        passed = False

    coarse_lines, fine_lines = _interface_lines(x, y, ne, levels, 0.5)
    if not coarse_lines or not fine_lines:
        logger.warning("Test mesh did not contain the expected coarse/fine interface")
        return False

    trace_error = 0.0
    hanging_error = 0.0
    hanging_count = 0
    for coarse_y, coarse_ne in coarse_lines:
        for fine_y, fine_ne in fine_lines:
            ylo = max(coarse_y[0], fine_y[0])
            yhi = min(coarse_y[-1], fine_y[-1])
            if yhi <= ylo:
                continue
            samples = np.linspace(ylo, yhi, 65)
            coarse_trace = np.interp(samples, coarse_y, coarse_ne)
            fine_trace = np.interp(samples, fine_y, fine_ne)
            trace_error = max(trace_error, np.max(np.abs(coarse_trace - fine_trace)))
            for y_node, ne_node in zip(fine_y, fine_ne):
                if y_node < ylo or y_node > yhi:
                    continue
                if not np.any(np.isclose(coarse_y, y_node)):
                    expected = np.interp(y_node, coarse_y, coarse_ne)
                    hanging_error = max(hanging_error, abs(ne_node - expected))
                    hanging_count += 1

    if hanging_count == 0:
        logger.warning("Test did not exercise any hanging interface nodes")
        passed = False
    if hanging_error > 5.0e-13 * scale:
        logger.warning("Hanging-node interpolation mismatch: %g", hanging_error / scale)
        passed = False
    if trace_error > 5.0e-13 * scale:
        logger.warning("Coarse/fine density trace mismatch: %g", trace_error / scale)
        passed = False

    wavelength = 351.0e-7
    electron_mass = 9.1093837139e-28
    light_speed = 2.99792458e10
    electron_charge = 4.80320471257e-10
    ncrit = (
        np.pi * electron_mass * light_speed**2 / (wavelength**2 * electron_charge**2)
    )
    if np.min(ne) < 0.0 or np.max(ne) >= ncrit:
        logger.warning("Nodal interpolation created a nonphysical or critical density")
        passed = False

    return passed
