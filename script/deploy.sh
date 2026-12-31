#!/usr/bin/env bash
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

# Build and install riot for every coordinate system, plus the `riot` launcher that
# picks the right one based on <riot>/coordinates in the input or restart file.
#
# usage: script/deploy.sh --prefix DIR [options] [-- ] [cmake configure arguments...]
#
#   --prefix DIR       install location (required)
#   --build-root DIR   where the per-coordinate build directories go
#                      (default: ./build-deploy)
#   --coords LIST      comma separated subset of cartesian,cylindrical,spherical
#   --clean            remove the build directories first
#   --python PYTHON    Python interpreter (path or command name) to build with and to base
#                      the installation's Python environment on. It needs numpy and the
#                      Python development files, and users of the installation must be able
#                      to read it. (default: the active virtual environment, or else
#                      whichever Python cmake finds)
#   --python-requirements FILE
#                      Python packages to install for users of the installation
#                      (default: script/deploy_python_requirements.txt)
#   --no-python-env    do not create a Python environment in the installation. An existing
#                      one is kept.
#   --python-env-only  only create or replace the Python environment of an existing
#                      installation, without building anything. Use this on a node with
#                      internet access if the node used to build has none.
#   -j N               parallel build jobs (default: all cores)
#   --color/--no-color force colored output on/off. By default color is on whenever
#                      the script is run from a terminal, even if its output is piped
#                      (e.g. to tee), and off if NO_COLOR is set, TERM=dumb, or there
#                      is no controlling terminal (cron, CI).
#   -h, --help         this message
#
# Any other argument is passed to every cmake configure, e.g.
#   script/deploy.sh --prefix ~/riot -DCMAKE_BUILD_TYPE=RelWithDebInfo \
#       -DMACHINE_CFG=/path/to/machine.cmake -DRIOT_ENABLE_CUDA=ON
# CMAKE_BUILD_TYPE defaults to Release.
#
# Resulting layout:
#   <prefix>/bin/riot                         launcher
#   <prefix>/libexec/riot/riot-<coordinates>  the executables
#   <prefix>/riot-env.sh, python/, share/    coordinate-independent riot-bundle (see
#                                             cmake/RiotInstall.cmake)
#   <prefix>/venv                             Python environment, activated by riot-env.sh
#                                             (see script/make_python_env.sh)
# Only install components are used, so the coordinate-specific libparthenon and headers
# are not installed.

set -euo pipefail
unset CDPATH # makes cd print the directory

src_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
libexec_dir="libexec/riot"
prefix=""
build_root="$PWD/build-deploy"
coords="cartesian,cylindrical,spherical"
clean=0
python=""
python_env=1
python_env_only=0
python_requirements="$src_dir/script/deploy_python_requirements.txt"
jobs=""
color=auto
cmake_args=()

usage() { sed -n '/^# Build and install riot/,/^set -euo/p' "${BASH_SOURCE[0]}" | sed '$d' | sed 's/^# \{0,1\}//'; }
die() { echo "deploy.sh: $*" >&2; exit 1; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --prefix)     [[ $# -ge 2 ]] || die "--prefix needs an argument"; prefix="$2"; shift 2 ;;
    --prefix=*)   prefix="${1#*=}"; shift ;;
    --build-root) [[ $# -ge 2 ]] || die "--build-root needs an argument"; build_root="$2"; shift 2 ;;
    --build-root=*) build_root="${1#*=}"; shift ;;
    --coords)     [[ $# -ge 2 ]] || die "--coords needs an argument"; coords="$2"; shift 2 ;;
    --coords=*)   coords="${1#*=}"; shift ;;
    --clean)      clean=1; shift ;;
    --python)     [[ $# -ge 2 ]] || die "--python needs an argument"; python="$2"; shift 2 ;;
    --python=*)   python="${1#*=}"; shift ;;
    --python-requirements)   [[ $# -ge 2 ]] || die "--python-requirements needs an argument"; python_requirements="$2"; shift 2 ;;
    --python-requirements=*) python_requirements="${1#*=}"; shift ;;
    --no-python-env) python_env=0; shift ;;
    --python-env-only) python_env_only=1; shift ;;
    --color)      color=1; shift ;;
    --no-color)   color=0; shift ;;
    -j)           [[ $# -ge 2 ]] || die "-j needs an argument"; jobs="$2"; shift 2 ;;
    -j[0-9]*)     jobs="${1#-j}"; shift ;;
    -h|--help)    usage; exit 0 ;;
    --)           shift ;;
    # rewrite `-D VAR=value` as `-DVAR=value` so that the checks below see it
    -D)           [[ $# -ge 2 ]] || die "-D needs an argument"; set -- "-D$2" "${@:3}" ;;
    -DPARTHENON_COORDINATES*|-DRIOT_EXECUTABLE_NAME*|-DRIOT_EXECUTABLE_INSTALL_DIR*|\
-DRIOT_LAUNCHER_LIBEXEC_DIR*|-DRIOT_BUILD_LAUNCHER*|-DCMAKE_INSTALL_PREFIX*)
                  die "$1 is set by deploy.sh (use --prefix for the install location)" ;;
    -S|-B|--install-prefix|-H) die "$1 is managed by deploy.sh" ;;
    *)            cmake_args+=("$1"); shift ;;
  esac
done

[[ -n "$prefix" ]] || { usage >&2; die "--prefix is required"; }
if [[ $python_env_only -eq 1 ]]; then
  [[ $python_env -eq 1 ]] || die "use either --python-env-only or --no-python-env, not both"
  [[ ${#cmake_args[@]} -eq 0 ]] || die "--python-env-only does not take cmake arguments: ${cmake_args[*]}"
  [[ -e "$prefix/riot-env.sh" ]] || die "there is no riot installation in '$prefix'"
fi
mkdir -p "$prefix"
prefix="$(cd "$prefix" && pwd -P)"

if [[ -n "$python" ]]; then
  for a in ${cmake_args[@]+"${cmake_args[@]}"}; do
    [[ "$a" != -DPython_EXECUTABLE* ]] || die "use either --python or -DPython_EXECUTABLE, not both"
  done
  python_path="$(type -P -- "$python")" || die "Python interpreter '$python' not found"
  # Make the path absolute, but keep symbolic links: a virtual environment's python is one
  python_path="$(cd "$(dirname -- "$python_path")" && pwd)/$(basename -- "$python_path")"
  "$python_path" -c 'import numpy' 2>/dev/null ||
    die "'$python_path' cannot import numpy, which riot needs to build"
  cmake_args+=("-DPython_EXECUTABLE=$python_path")
fi

if [[ $python_env -eq 1 && ! -r "$python_requirements" ]]; then
  die "cannot read Python requirements file '$python_requirements'"
fi

# The installation records the Python that riot was built with (path and version), so that
# its environment can be created later, on another node
python_record="$prefix/libexec/riot/python"

# usage: python_version PYTHON
python_version() { "$1" -c 'import sys; print("%d.%d" % sys.version_info[:2])'; }

# Print the command that creates the environment
python_env_command() {
  local cmd=("$src_dir/script/deploy.sh" --prefix "$prefix" --python-env-only)
  if [[ "$python_requirements" != "$src_dir/script/deploy_python_requirements.txt" ]]; then
    cmd+=(--python-requirements "$(cd "$(dirname -- "$python_requirements")" && pwd)/$(basename -- "$python_requirements")")
  fi
  printf '  '; printf ' %q' "${cmd[@]}"; echo
}

# usage: make_python_env PYTHON
make_python_env() {
  echo "==== python environment ===="
  "$src_dir/script/make_python_env.sh" "$1" "$prefix/venv" "$python_requirements" && return
  { echo
    echo "deploy.sh: riot is installed in $prefix, but creating its Python environment failed."
    if [[ -e "$prefix/venv" ]]; then echo "The existing environment was kept."; fi
    echo "If this node has no internet access, run this on one that does:"
    python_env_command
  } >&2
  exit 1
}

if [[ $python_env_only -eq 1 ]]; then
  if [[ -r "$python_record" ]]; then
    { read -r built_with; read -r built_version; } < "$python_record"
    if [[ -z "$python" ]]; then
      python_path="$built_with"
      [[ -x "$python_path" ]] || die "riot was built with '$python_path', which this node does not have. Choose the same Python with --python."
    elif [[ "$(python_version "$python_path")" != "$built_version" ]]; then
      die "'$python_path' is Python $(python_version "$python_path"), but riot was built with Python $built_version"
    fi
  elif [[ -z "$python" ]]; then
    die "'$prefix' does not record which Python riot was built with. Choose the same one with --python."
  fi
  make_python_env "$python_path"
  exit 0
fi

if [[ -z "$jobs" ]]; then
  jobs="$(getconf _NPROCESSORS_ONLN 2>/dev/null || sysctl -n hw.ncpu 2>/dev/null || echo 4)"
fi

# Release unless the user said otherwise
have_build_type=0
for a in ${cmake_args[@]+"${cmake_args[@]}"}; do
  [[ "$a" == -DCMAKE_BUILD_TYPE* ]] && have_build_type=1
done
if [[ $have_build_type -eq 0 ]]; then
  cmake_args+=("-DCMAKE_BUILD_TYPE=Release")
fi

# Color: compilers and cmake disable it when stdout is not a tty, which is the case
# when the output is piped to tee. A controlling terminal is a better indicator.
if [[ "$color" == auto ]]; then
  color=0
  if [[ -z "${NO_COLOR:-}" && "${TERM:-dumb}" != dumb ]] &&
     { [[ -t 1 ]] || [[ -t 2 ]] || { : >/dev/tty; } 2>/dev/null; }; then
    color=1
  fi
fi
if [[ "$color" == 1 ]]; then
  export CLICOLOR_FORCE=1
  have_color_flag=0
  for a in ${cmake_args[@]+"${cmake_args[@]}"}; do
    [[ "$a" == -DCMAKE_COLOR_DIAGNOSTICS* ]] && have_color_flag=1
  done
  [[ $have_color_flag -eq 0 ]] && cmake_args+=("-DCMAKE_COLOR_DIAGNOSTICS=ON")
fi

IFS=',' read -r -a coord_list <<< "$coords"
for c in "${coord_list[@]}"; do
  case "$c" in cartesian|cylindrical|spherical) ;; *) die "unknown coordinate system '$c'" ;; esac
done

parthenon_coord_type() {
  case "$1" in
    cartesian)   echo UniformCartesian ;;
    cylindrical) echo UniformCylindrical ;;
    spherical)   echo UniformSpherical ;;
  esac
}

# ---- configure and build everything before installing anything ----------------------
first="${coord_list[0]}"
for c in "${coord_list[@]}"; do
  bdir="$build_root/$c"
  [[ $clean -eq 1 ]] && rm -rf "$bdir"
  extra=()
  # the launcher only needs to be built once
  [[ "$c" == "$first" ]] && extra+=("-DRIOT_BUILD_LAUNCHER=ON") || extra+=("-DRIOT_BUILD_LAUNCHER=OFF")
  echo "==== [$c] configure ===="
  cmake -S "$src_dir" -B "$bdir" \
    -DPARTHENON_COORDINATES="$(parthenon_coord_type "$c")" \
    -DRIOT_EXECUTABLE_NAME="riot-$c" \
    -DRIOT_EXECUTABLE_INSTALL_DIR="$libexec_dir" \
    -DRIOT_LAUNCHER_LIBEXEC_DIR="$libexec_dir" \
    -DCMAKE_INSTALL_PREFIX="$prefix" \
    "${extra[@]}" ${cmake_args[@]+"${cmake_args[@]}"}
  echo "==== [$c] build ===="
  cmake --build "$bdir" -j "$jobs"
done

# ---- install ---------------------------------------------------------------------------
# Only components are installed (never the libraries/headers of any one variant). The
# first variant installs the coordinate-independent riot-bundle and the launcher; every
# variant installs its own executable.
for c in "${coord_list[@]}"; do
  bdir="$build_root/$c"
  echo "==== [$c] install ===="
  if [[ "$c" == "$first" ]]; then
    cmake --install "$bdir" --component riot-bundle
    cmake --install "$bdir" --component riot-launcher
  fi
  cmake --install "$bdir" --component riot-executable
done

cache_value() { sed -n "s/^$1:[^=]*=//p" "$build_root/$first/CMakeCache.txt"; }

python_path="$(cache_value RIOT_PYTHON_EXECUTABLE)"
if [[ -n "$python_path" ]]; then
  { echo "$python_path"; python_version "$python_path"; } > "$python_record"
  if [[ $python_env -eq 1 ]]; then make_python_env "$python_path"; fi
else
  rm -f "$python_record"
fi

echo
echo "Installed to $prefix"
bindir="$(cache_value CMAKE_INSTALL_BINDIR)"
echo "  launcher:    $prefix/${bindir:-bin}/riot"
for c in "${coord_list[@]}"; do echo "  executable:  $prefix/$libexec_dir/riot-$c"; done
if [[ -n "$python_path" ]]; then
  problem=""
  if [[ ! -e "$prefix/venv" ]]; then
    problem="The installation has no Python environment."
  elif [[ "$(python_version "$prefix/venv/bin/python3" 2>/dev/null)" != "$(python_version "$python_path")" ]]; then
    problem="WARNING: The Python environment is not for the Python version riot was built with."
  fi
  if [[ -n "$problem" ]]; then
    echo
    echo "$problem"
    echo "To create it, run this on a node with internet access:"
    python_env_command
  fi
fi
