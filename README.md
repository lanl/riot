<p align="center">
  <img src="riot_logo.png" alt="Riot Logo" width="100%">
</p>

RIOT is a performance portable, multiphysics code targeting high
energy density physics, astrophysics, and related phenomena. It
builds on an ecosystem of open source capabilities, linked to below.

Documentation is available at
[https://lanl.github.io/riot](https://lanl.github.io/riot). Some example inputs are also provided as a jumping off point.

# Physics
- Hydrodynamics
- Multi-material, multi-phase
- Arbitrary EOS (via <a href="https://github.com/lanl/singularity-eos">singularity-eos</a>)
- Pressure-temperature equilibrium closure for mixtures
- Multi-group P1 radiation transport
- Multi-group S<sub>n</sub> transport
- Arbitrary gray and multi-group opacities (via <a href="https://github.com/lanl/singularity-opac">singularity-opac</a>)
- Nuclear reactions
- Electron thermal conduction
- Ion thermal conduction
- Ionization
- Electron/ion nonequilibrium
- Laser energy deposition
- BHR turbulence model
- Prescribed energy sources
- Constant gravity

# Features
- Built on <a href="https://github.com/parthenon-hpc-lab/parthenon">parthenon</a>, which provides
    - Block-structured adaptive mesh refinement
    - Portable and highly performant execution across CPU and GPU architectures (leveraging <a href="https://github.com/kokkos/kokkos/kokkos">kokkos</a>)
    - Highly scalable
    - Native solvers, including geometric multigrid and Krylov subspace methods
    - Sparse representations of material data
    - Task parallel execution
- Adaptive sparse physics
- Flexible setup using Python
- Inline diagnostics
- Plugin infrastructure to allow for easy extensions

## Build instructions

For detailed build instructions, see the [build document](https://lanl.github.io/riot/main/src/building.html).

## Notes on python

The code builds by default with support for inline calls to Python, which requires Python be installed on the system with development components (this is typical) and that NumPy be installed.  This can be disabled at cmake configuration time via `-DRIOT_BUILD_PYTHON=OFF`.  When Python is invoked, it must be able to find not only the file(s) containing the functionality you have defined, but also any imported modules.  The recommended way of specifying search paths for these modules is by setting the environment variable `PYTHONPATH`.  Two often useful modules are `script/inputs/riot.py` and the singularity-eos python bindings that enable calls to equations of state, which are built along with riot and show up in the build directory within `singularity-eos/python` as `singularity_eos.cpython-*`.  Pointing your `PYTHONPATH` at these directories should enable their use in your own Python files.

For a self-contained Riot bundle, configure with an explicit install prefix and build the
`riot-install` target. Using a virtual environment while configuring is recommended so
CMake finds a known Python interpreter and NumPy installation:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install numpy matplotlib cycler h5py

cmake -S . -B build \
  -DPython_ROOT_DIR="$VIRTUAL_ENV" \
  -DCMAKE_INSTALL_PREFIX="$PWD/riot-install"
cmake --build build --target riot-install -j
source riot-install/riot-env.sh
```

The installed tree contains the `riot` and `rshow` executables in `bin`, `riot.py`,
`rshow.py`, `rshowlib`, `parthenon_tools`, and the `singularity_eos` extension in
`python`, and a source snapshot (including inputs, scripts, documentation, and the
direct Riot, Parthenon, Singularity-EOS, and Singularity-Opac sources) in
`share/riot/source`. When installing from a git checkout, the snapshot holds only files
tracked by git, including local modifications to them. Sourcing
`riot-env.sh` adds the executable to `PATH`, adds the Python module and script
directories to `PYTHONPATH`, and defines `RIOT_ROOT`, `RIOT_SOURCE_DIR`,
`RIOT_INPUT_DIR`, and `RIOT_SCRIPT_DIR`.

### Coordinate systems

The coordinate system is a compile-time choice, so a build produces an executable for
one coordinate system. The coordinate system of a run is set in the input file with
`coordinates = cartesian|cylindrical|spherical` in the `<riot>` block. If it is not set,
an executable adds it with the coordinate system it was built for. Either way it is stored
in restart files with the rest of the input. An executable aborts if the value does not
match the coordinate system it was built for.

To build and install all three, plus a `riot` launcher that reads `<riot>/coordinates`
from the restart file (`-r` or `-a`), the input file (`-i`), and command line overrides, and
runs the matching executable (Cartesian, with a warning, if it is not set), use

```bash
script/deploy.sh --prefix path_to_install [-DCMAKE_BUILD_TYPE=...] [other cmake args]
```

(`Release` is the default build type). This installs `bin/riot` (the launcher), the
executables `libexec/riot/riot-{cartesian,cylindrical,spherical}`, and the
coordinate-independent riot bundle described above. The launcher finds the executables
relative to its own location, so the install tree can be moved or copied, but must be
kept intact. A single build can instead be configured with `-DPARTHENON_COORDINATES=...`
and `-DRIOT_EXECUTABLE_NAME=...` (the `riot-install` target then installs it as usual).

The `rshow` launcher uses the installation's Python environment if there is one (see
below), and otherwise `python3` from the active environment. Set `RIOT_PYTHON` to
an alternative interpreter if needed. That Python environment must provide rshow's
runtime dependencies, including NumPy, Matplotlib, Cycler, h5py, and either PySide6
(preferred Qt front end) or Tk. Choose a front end with `rshow --gui qt|tk` (see the
rshow documentation). The bundle
provides Parthenon's `phdf` reader through the installed `parthenon_tools` package.

Nested third-party source trees such as Kokkos, Kokkos-Kernels, Catch2, Eigen,
Ports-of-Call, and pybind11 are intentionally excluded from the source snapshot. Spiner
is included with both Singularity source trees.

The bundle does not copy platform runtime libraries such as MPI, HDF5, the C++
runtime, or the Python shared library. Load the same environment modules, or provide
ABI-compatible versions of those libraries, on the destination system.

`script/deploy.sh` also creates a Python environment for the users of the installation
in `<prefix>/venv`. It is based on the Python that riot was built with, which can be
chosen with `--python /path/to/python3`. It holds the packages listed in
`script/deploy_python_requirements.txt`; pass `--python-requirements FILE` for a
different list or `--no-python-env` to skip it. Sourcing `riot-env.sh` activates it, for
`python3`, `rshow`, and the Python code that riot calls, and `deactivate` undoes it. It
can be moved along with the rest of the installation, but the Python installation it is
based on must stay in place and be readable by all users. The `riot-install` target does
not create this environment; run `script/make_python_env.sh` to add it, or activate a
compatible one before running riot.

Note that if your Python version does not match the version used to build riot, you may encounter compatibility issues.  One potential indication of this is that you get import failures when trying to import singularity-eos.

## Formatting

The code is formatted with clang-format-20. To format the code run

```bash
CFM=/path/to/clang/format VERBOSE=1 ./script/format.sh
```

## Primary Contributors (alphabetical)
- Josh Dolence (CAI-2, LANL)
- Sam Jones (T-5, LANL)
- Chad Meyer (XCP-4, LANL)
- Jonah Miller (CAI-2, LANL)
- Patrick Mullen (CAI-2, LANL)
- Luke Roberts (CAI-2, LANL)

## 

LANL's Richard P. Feynman Center for Innovation assigned Riot number O5171.
