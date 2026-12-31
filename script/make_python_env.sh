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

# Create the Python environment of a riot installation: a virtual environment based on the
# Python that riot was built with, holding the packages in a requirements file. Called by
# script/deploy.sh.
#
# usage: script/make_python_env.sh PYTHON DIR REQUIREMENTS
#
#   PYTHON        the Python interpreter riot was built with
#   DIR           directory of the environment. One that this script created earlier is
#                 replaced, but only once the new one is complete.
#   REQUIREMENTS  pip requirements file
#
# This needs access to a package index. pip's own configuration applies, e.g. PIP_INDEX_URL for a mirror, or PIP_FIND_LINKS and
# PIP_NO_INDEX for a directory of downloaded wheels.
#
# The environment can be moved with the rest of the installation, but it always needs the
# Python installation it is based on.

set -euo pipefail
unset CDPATH # makes cd print the directory

die() { echo "make_python_env.sh: $*" >&2; exit 1; }
[[ $# -eq 3 ]] || die "expected 3 arguments: PYTHON DIR REQUIREMENTS"
python="$1"; venv="$2"; requirements="$3"
marker=".riot-python-env"

[[ -x "$python" ]] || die "Python interpreter '$python' not found"
[[ -r "$requirements" ]] || die "cannot read requirements file '$requirements'"
[[ ! -e "$venv" || -e "$venv/$marker" ]] ||
  die "'$venv' exists but was not created by this script; remove it or use another prefix"

# Packages in the caller's environment must not affect what is installed
unset PYTHONPATH PYTHONHOME

# riot is compiled against numpy's C API, so users need a numpy that matches the build
numpy_version="$("$python" -c 'import numpy; print(numpy.__version__)')" ||
  die "'$python' does not have numpy"

# Create the environment next to its final location and move it there when it is complete,
# so that a failure does not damage an existing environment
mkdir -p "$(dirname -- "$venv")"
venv="$(cd "$(dirname -- "$venv")" && pwd -P)/$(basename -- "$venv")"
new="$venv.new.$$"
old="$venv.old.$$"
trap 'rm -rf "$new"' EXIT
"$python" -m venv --prompt riot "$new"
touch "$new/$marker"
constraints="$new/riot-constraints.txt"
echo "numpy==$numpy_version" > "$constraints"
"$new/bin/python3" -m pip install --disable-pip-version-check \
  -c "$constraints" -r "$requirements" ||
  die "pip could not install the packages, so no environment was created or replaced"

# Make the environment movable. The commands that pip installs (and pip itself) hold the
# absolute path of the environment; have them look for python next to themselves instead.
# The activate scripts hold it too and are replaced by riot-env.sh.
rm -f "$new"/bin/activate* "$new"/bin/Activate*
"$new/bin/python3" - "$new/bin" <<'PYTHON'
import pathlib
import re
import sys

bindir = pathlib.Path(sys.argv[1])
# either "#!<bindir>/python" or, for long paths, pip's "#!/bin/sh" + exec equivalent
old = re.compile(
    rb"\A#!(?:/bin/sh\n'''exec' )?\"?"
    + re.escape(bytes(bindir))
    + rb"/python[0-9.]*[^\n]*\n(?:' '''\n)?"
)
new = b"""#!/bin/sh
'''exec' "$(dirname -- "$(realpath -- "$0")")/python3" "$0" "$@"
' '''
"""
for script in bindir.iterdir():
    if script.is_symlink() or not script.is_file():
        continue
    data = script.read_bytes()
    if old.match(data):
        script.write_bytes(old.sub(lambda _: new, data, count=1))
PYTHON

if [[ -e "$venv" ]]; then
  mv "$venv" "$old"
fi
if ! mv "$new" "$venv"; then
  [[ ! -e "$old" ]] || mv "$old" "$venv"
  die "could not move the new environment to '$venv'"
fi
rm -rf "$old"

base="$("$venv/bin/python3" -c 'import sys; print(sys.base_prefix)')"
echo "Python environment: $venv"
echo "  based on $base, which users of this installation must be able to read"
