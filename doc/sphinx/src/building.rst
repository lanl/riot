.. This file was made with the assistance of generative AI.

.. _building-doc:

Building ``riot``
===================

``riot`` builds on Linux with CMake. Windows users should build it in Windows
Subsystem for Linux (WSL); after WSL is installed, the Linux build steps are
the same as on Ubuntu.

Prerequisites
-------------

``riot`` requires CMake 3.26 or newer, a C++17-capable compiler, MPI, and a
parallel HDF5 installation. For Ubuntu, install the base dependencies with:

.. code-block:: bash

   sudo apt update
   sudo apt install -y build-essential libhdf5-mpich-dev git cmake curl \
     python3 python3-dev python3-venv

Clone ``riot`` and all required submodules:

.. code-block:: bash

   git clone --recursive git@github.com:lanl/riot.git
   cd riot

If the repository was cloned without submodules, initialize them before
configuring:

.. code-block:: bash

   git submodule update --init --recursive

Python environment
------------------

``riot``'s Python interface requires Python development files and NumPy. A virtual
environment keeps Python packages isolated from the system installation:

.. code-block:: bash

   python3 -m venv riot_venv
   . riot_venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install numpy

This environment is only used to build ``riot``. The installation gets its own, with the
packages that input scripts and ``rshow`` need.

Build and install
-----------------

With the virtual environment active, build and install ``riot`` for all coordinate
systems:

.. code-block:: bash

   script/deploy.sh --prefix "$HOME/riot-install"

This also downloads the Python packages for the installation, which take more than 1 GB.
See :ref:`deploy-doc` for the options, for example to build fewer coordinate systems or to
install fewer packages.

Run an example
--------------

In each new terminal, set up the environment first. Nothing else needs to be activated:

.. code-block:: bash

   source "$HOME/riot-install/riot-env.sh"

Then run the triple point example from any directory:

.. code-block:: bash

   mkdir triple && cd triple
   riot -i "$(python3 "$RIOT_INPUT_DIR/triple/triple.py")"
   mpirun -np 4 riot -i "$(python3 "$RIOT_INPUT_DIR/triple/triple.py")"

The Python script writes the input file ``triple.rin`` to the current directory and prints
its name. The final command runs the example with four MPI ranks. ``riot`` warns that the
input does not set the coordinate system and uses Cartesian coordinates, which is correct
for this example.

To develop ``riot`` itself, build one coordinate system with CMake instead, as described
in the next section. The executable is then ``src/riot`` in the build directory. See
:ref:`chap:python` for how to make the Python modules available when running from there.

.. _coordinate-systems-doc:

Coordinate systems
------------------

The coordinate system is selected when ``riot`` is compiled. A single build
produces one executable, for the system chosen with the CMake parameter
``PARTHENON_COORDINATES``, which may be ``UniformCartesian`` (the default),
``UniformCylindrical``, or ``UniformSpherical``:

.. code-block:: bash

   cmake -S . -B build-cyl -DPARTHENON_COORDINATES=UniformCylindrical
   cmake --build build-cyl --parallel 6

The coordinate system of a run is declared in the input file with the
``coordinates`` parameter in the ``<riot>`` block:

.. code-block:: none

   <riot>
   coordinates = cylindrical   # cartesian, cylindrical, or spherical

If the parameter is not set, the executable adds it to the input with the
coordinate system it was compiled for. The value is stored in restart files with
the rest of the input, so a restart uses the coordinate system of the run that
wrote it. An executable stops with an error if the input requests a different
coordinate system than the one it was compiled for.

.. _deploy-doc:

Building all coordinate systems
-------------------------------

``script/deploy.sh`` configures, builds, and installs ``riot`` for all three
coordinate systems, together with a launcher that chooses between them:

.. code-block:: bash

   script/deploy.sh --prefix /path/to/install

Any other argument is passed to every CMake configuration. The build type is
``Release`` unless you pass ``-DCMAKE_BUILD_TYPE=...``:

.. code-block:: bash

   script/deploy.sh --prefix /path/to/install \
     -DCMAKE_BUILD_TYPE=RelWithDebInfo -DMACHINE_CFG=/path/to/machine.cmake

The script keeps one build directory per coordinate system under
``./build-deploy`` and builds all of them before installing any, so a failed
build does not leave a partial installation. Its options are:

``--prefix DIR``
   Installation directory (required).

``--build-root DIR``
   Location of the build directories (default ``./build-deploy``).

``--coords LIST``
   Comma-separated subset of ``cartesian,cylindrical,spherical``. The first
   entry also installs the launcher and the shared files described below.

``--clean``
   Remove the build directories before configuring.

``--python PYTHON``
   Python interpreter to build with, as a path or a command name such as
   ``python3.12``. See :ref:`deployed-python-doc`.

``--python-requirements FILE``
   Python packages to install for the users of the installation (default:
   ``script/deploy_python_requirements.txt``). See :ref:`deployed-python-doc`.

``--no-python-env``
   Do not create a Python environment in the installation. An existing one is kept.

``--python-env-only``
   Only create or replace the Python environment of an existing installation. See
   :ref:`offline-deploy-doc`.

``-j N``
   Number of parallel build jobs (default: all cores).

``--color`` and ``--no-color``
   Force colored output on or off. By default color is used whenever the script
   runs in a terminal, including when its output is piped to ``tee``, unless
   ``NO_COLOR`` is set or ``TERM=dumb``.

``deploy.sh`` sets the coordinate system, the executable name, the install
location, and the installation prefix itself, and rejects attempts to pass them
as CMake arguments (use ``--prefix`` for the prefix).

The installation contains:

``bin/riot``
   The launcher. Use this command to run simulations.

``libexec/riot/riot-cartesian``, ``riot-cylindrical``, ``riot-spherical``
   The executables for each coordinate system.

``bin/rshow``, ``python/``, ``share/riot/source``, ``riot-env.sh``
   The files that do not depend on the coordinate system: the visualization
   tools, the Python modules (including ``riot.py`` and the ``singularity_eos``
   extension), a snapshot of the source with inputs and scripts, and a script
   that adds the installation to ``PATH`` and ``PYTHONPATH``. When installing from
   a git checkout, the snapshot holds only files tracked by git, including local
   modifications to them.

``venv``
   The Python environment for users of the installation, described below.

The libraries and headers of Parthenon and Kokkos are not installed, since they
differ between coordinate systems.

Run simulations through the launcher exactly as with a single executable,
including under MPI:

.. code-block:: bash

   source /path/to/install/riot-env.sh
   riot -i problem.in
   mpirun -np 4 riot -r problem.out1.00010.rhdf

The launcher determines the coordinate system the way ``riot`` determines its
input. It starts from the input embedded in the restart file (``-r`` or ``-a``),
applies the input file (``-i``) on top of it, and then applies command line
overrides such as ``riot/coordinates=spherical``. If none of these set
``coordinates``, the launcher prints a warning and uses the Cartesian executable, so
inputs for the other coordinate systems must set it to be run through the launcher.
The launcher then runs the matching executable by replacing itself with it, so all
remaining arguments are passed on unchanged and the launcher adds no overhead during
the run. Reading a restart file requires HDF5, which the launcher links to.

The launcher finds the executables relative to its own location, regardless of
``PATH`` or symbolic links, so the installation can be moved or copied as a whole.
The ``libexec/riot`` directory must stay in place next to ``bin``; the launcher
reports the path it expected if an executable is missing. The ``riot-<coordinates>``
executables can also be run directly, in which case the check described above still
guards against a mismatched input.

.. _deployed-python-doc:

Python in a deployed installation
---------------------------------

``deploy.sh`` creates a virtual environment in ``venv`` under the prefix. It is based
on the Python that ``riot`` was built with, and holds the packages listed in
``script/deploy_python_requirements.txt``, with NumPy pinned to the version used for
the build. To use it, source ``riot-env.sh``:

.. code-block:: bash

   source /path/to/install/riot-env.sh

``python3``, ``rshow``, and the Python code that ``riot`` calls then all use this
environment, whichever Python was active before, and can import its packages as well as
``riot.py``, ``singularity_eos``, ``parthenon_tools``, and ``rshowlib``. Packages on a
``PYTHONPATH`` that was already set take precedence, so ``riot-env.sh`` prints a warning
in that case. ``riot`` reports the environment it uses when it starts Python.

As with other virtual environments, the prompt shows that the environment is active,
here with ``(riot)``, unless ``VIRTUAL_ENV_DISABLE_PROMPT`` is set. ``deactivate``
undoes everything that ``riot-env.sh`` did, and returns to the virtual environment that
was active before, if any.

Choose the Python with ``--python``:

.. code-block:: bash

   script/deploy.sh --prefix /path/to/install --python /path/to/python3.12

This Python is used to build ``riot`` and the ``singularity_eos`` module, and is what the
environment is based on. It needs NumPy and the Python development files. Without
``--python``, CMake uses the active virtual environment, or searches for a Python if none
is active. Add ``--clean`` when changing the Python of existing build directories.

To change the packages, edit ``script/deploy_python_requirements.txt`` or pass another
file with ``--python-requirements``. Deploying again to the same prefix replaces the
environment. ``pip`` needs access to a package index. Set ``PIP_INDEX_URL`` to use a
mirror, or see :ref:`offline-deploy-doc` if there is no internet access.

The environment can be moved together with the installation. It does not contain Python
itself: the Python installation that it is based on, which ``deploy.sh`` prints, must
remain at the same path and be readable by all users. On a shared system, build with a
Python that is available to everyone, such as one from a module, and not one in a home
directory.

.. _offline-deploy-doc:

Building on nodes without internet access
-----------------------------------------

Creating the Python environment needs a package index, which the compute nodes of many
clusters cannot reach. In that case, build ``riot`` on a compute node without the
environment:

.. code-block:: bash

   script/deploy.sh --prefix /path/to/install --python /path/to/python3 --no-python-env

Then add the environment on a login node. This does not build anything:

.. code-block:: bash

   script/deploy.sh --prefix /path/to/install --python-env-only

It uses the Python that ``riot`` was built with, which the installation records, so that
Python must be available on both nodes. Both must also see the same file system and have
the same processor architecture. Repeat the second step only to change the packages or
the Python version. Later builds with ``--no-python-env`` keep the environment.

If the environment cannot be created, ``deploy.sh`` leaves an existing one unchanged and
prints the command to run on another node.

If no login node can be used for this, download the packages on a machine with the same
operating system, architecture, and Python version, and copy them to the cluster:

.. code-block:: bash

   python3 -m pip download -d wheels -r script/deploy_python_requirements.txt \
     "numpy==$(python3 -c 'import numpy; print(numpy.__version__)')"

Then set ``PIP_NO_INDEX=1`` and ``PIP_FIND_LINKS=/path/to/wheels`` when running
``deploy.sh``. NumPy must have the same version as in the Python used to build.

Relocatable bundle of a single build
------------------------------------

A single build, with whichever coordinate system it was configured for, can be
installed on its own as a self-contained bundle with the ``riot-install`` target:

.. code-block:: bash

   cmake -S . -B build -DCMAKE_INSTALL_PREFIX="$PWD/riot-install"
   cmake --build build --target riot-install --parallel 6
   source riot-install/riot-env.sh

This installs ``bin/riot``, which is the compiled executable itself in this case,
along with the shared files listed above. The same pieces can be installed
individually, since they are separate CMake install components:

``riot-bundle``
   Python modules, ``rshow``, the source snapshot, and ``riot-env.sh``.

``riot-executable``
   The ``riot`` executable. Its name and location are set by
   ``RIOT_EXECUTABLE_NAME`` (default ``riot``) and
   ``RIOT_EXECUTABLE_INSTALL_DIR`` (default ``bin``).

``riot-launcher``
   The launcher, built when ``RIOT_BUILD_LAUNCHER=ON``. Because it must not
   have the same name as the executable, this requires a different
   ``RIOT_EXECUTABLE_NAME``.

For example, ``cmake --install build --component riot-executable`` installs only
the executable. This is how ``deploy.sh`` combines several builds in one
prefix. The bundle does not include MPI, HDF5, the C++ runtime, or the Python
shared library, so the same modules or ABI-compatible versions must be available
where it is used. The Python extension is tied to the Python version used to
build it. The ``riot-install`` target does not create the Python environment
described above, but ``script/make_python_env.sh`` can add one:

.. code-block:: bash

   script/make_python_env.sh "$(command -v python3)" riot-install/venv \
     script/deploy_python_requirements.txt

.. _plugins-doc:

Optional plugin physics
-----------------------

The optional CMake parameter ``PLUGINS_DIR`` enables additional plugin physics
from a downstream source directory. Add it to the configuration command above:

.. code-block:: bash

   cmake -S . -B build -DPLUGINS_DIR=/absolute/path/to/plugins
   cmake --build build --parallel 6

The directory must contain a ``CMakeLists.txt``.

Plugins are compiled into ``riot``. When ``PLUGINS_DIR`` is empty (the default),
the build uses the no-op implementations in ``src/plugin_stubs``. Set
``-DPLUGINS_DIR=`` to restore that behavior in an existing build directory.

See :ref:`implementing-plugins` in the programmer's guide for the required
interface functions and plugin CMake setup.

Building in WSL
---------------

Install WSL and Ubuntu from an elevated Windows PowerShell prompt:

.. code-block:: powershell

   wsl --list --online
   wsl --install Ubuntu-24.04

Restart Windows if prompted, launch Ubuntu, and create a Linux username and
password. Then follow the Ubuntu instructions above inside the Ubuntu terminal.
Windows drives are available under ``/mnt``; for example, the ``C:`` drive is
mounted at ``/mnt/c``.

Installing dependencies with Micromamba
---------------------------------------

Micromamba can provide the compilers, CMake, MPI, parallel HDF5, and Python, without
administrator rights. It replaces both the system packages and the Python virtual
environment described above. Install it and create an environment:

.. code-block:: bash

   "${SHELL}" <(curl -L micro.mamba.pm/install.sh)
   source ~/.bashrc
   micromamba create -n riot -c conda-forge python=3.12 numpy 'hdf5=*=mpi_openmpi*' \
     zlib cmake cxx-compiler c-compiler pkg-config

On macOS, add ``lld`` to the list of packages.

``mpi_openmpi`` selects Open MPI. MPICH (``mpi_mpich``) also works, but was much slower
on a Mac: the triple point example took 10 times longer with 8 ranks, which is also longer
than with one rank.

Then build and install ``riot`` with this environment:

.. code-block:: bash

   micromamba activate riot
   script/deploy.sh --prefix "$HOME/riot-install" \
     --python "$CONDA_PREFIX/bin/python3" \
     -DCMAKE_PREFIX_PATH="$CONDA_PREFIX" \
     -DHDF5_ROOT="$CONDA_PREFIX" \
     -DHDF5_IS_PARALLEL=ON \
     -DHDF5_PREFER_PARALLEL=ON

To run ``riot``, activate the Micromamba environment in each new terminal before setting
up the installation. Otherwise ``mpirun`` may belong to a different MPI than the one
``riot`` was built with, and parallel runs fail:

.. code-block:: bash

   micromamba activate riot
   source "$HOME/riot-install/riot-env.sh"

Keep the Micromamba environment, since the installation uses its Python, MPI, and HDF5.

Build options
-------------

Pass options to CMake as ``-DOPTION=VALUE``. The options below are defined by
``riot``; additional Parthenon and Kokkos options are available from their
documentation.

.. list-table::
   :class: wraptable
   :header-rows: 1
   :widths: 32 12 56

   * - Option
     - Default
     - Description
   * - ``CMAKE_BUILD_TYPE``
     - ``RelWithDebInfo``
     - Build configuration. Common alternatives are ``Debug`` and ``Release``.
   * - ``PLUGINS_DIR``
     - empty
     - Optional source directory containing a ``CMakeLists.txt`` to enable
       additional plugin physics. See :ref:`plugins-doc` for the build setup
       and a link to the implementation guide.
   * - ``RIOT_ENABLE_UNIT_TESTS``
     - ``OFF``
     - Build ``riot`` unit tests.
   * - ``RIOT_ENABLE_REGRESSION_TESTS``
     - ``OFF``
     - Build ``riot`` regression tests.
   * - ``RIOT_REGRESSION_GOLD_VER``
     - ``20260830``
     - Version of the regression-gold GitHub Release asset to use.
   * - ``RIOT_REGRESSION_GOLD_HASH``
     - SHA-512 for the default gold archive
     - Expected SHA-512 of the selected regression-gold archive. Set this with
       ``RIOT_REGRESSION_GOLD_VER`` when selecting a different version.
   * - ``RIOT_REGRESSION_GOLD_SYNC``
     - ``ON``
     - Download and extract the selected regression-gold archive during CMake
       configuration when regression tests are enabled.
   * - ``RIOT_REGRESSION_GOLD_LOCAL``
     - unset
     - Path to a pre-downloaded regression-gold archive. When set, CMake uses
       this file instead of downloading from GitHub, after verifying it against
       ``RIOT_REGRESSION_GOLD_HASH``. Useful on systems where the build node has
       no internet access: fetch the archive ahead of time (for example on a
       login node) and point this option at it.
   * - ``RIOT_ENABLE_CUDA``
     - ``OFF``
     - Enable CUDA support in ``riot`` and its in-tree dependencies.
   * - ``RIOT_ENABLE_HDF5``
     - ``ON``
     - Enable HDF5 support. MPI builds require a parallel HDF5 installation.
   * - ``RIOT_ENABLE_MPI``
     - ``ON``
     - Enable MPI support.
   * - ``RIOT_ENABLE_OPENMP``
     - ``OFF``
     - Enable OpenMP support in ``riot`` and Parthenon.
   * - ``RIOT_ENABLE_WARNINGS``
     - ``OFF``
     - Enable compiler warnings.
   * - ``RIOT_ENABLE_SANITIZE``
     - ``OFF``
     - Enable the address sanitizer.
   * - ``RIOT_ENABLE_NDI``
     - ``OFF``
     - Enable NDI support for the ``ndi2spiner`` tool.
   * - ``RIOT_BUILD_NDI``
     - ``ON`` when NDI is enabled
     - Build the bundled NDI dependency. This option is available only when
       ``RIOT_ENABLE_NDI=ON``.
   * - ``RIOT_BUILD_CATCH2``
     - ``ON``
     - Build the bundled Catch2. Set to ``OFF`` to use a system Catch2 package.
   * - ``RIOT_BUILD_PARTHENON``
     - ``ON``
     - Build the bundled Parthenon. Set to ``OFF`` to use an installed package.
   * - ``RIOT_BUILD_SINGULARITY``
     - ``ON``
     - Build the bundled singularity-eos. Set to ``OFF`` to use an installed package.
   * - ``RIOT_BUILD_PYTHON``
     - ``ON``
     - Build ``riot``'s Python interface.
   * - ``RIOT_BUILD_CAD``
     - ``OFF``
     - Enable CAD-file support through OpenCASCADE.
   * - ``RIOT_MAX_MATERIALS``
     - ``16``
     - Maximum number of materials stored per mesh block.
   * - ``RIOT_MAX_STRONG``
     - ``16``
     - Maximum number of strong materials.
   * - ``RIOT_MAX_ADV``
     - ``32``
     - Maximum number of advected quantities.
   * - ``RIOT_MAX_GROUPS``
     - ``64``
     - Maximum number of radiation energy groups.
   * - ``PARTHENON_COORDINATES``
     - ``UniformCartesian``
     - Coordinate system: ``UniformCartesian``, ``UniformCylindrical``, or
       ``UniformSpherical``. Use a separate build directory for each choice.
   * - ``MACHINE_CFG``
     - unset
     - Path to a Parthenon machine-configuration file for compiler and platform
       defaults.
