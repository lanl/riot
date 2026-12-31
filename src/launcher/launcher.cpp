//========================================================================================
// (C) (or copyright) 2026. Triad National Security, LLC. All rights reserved.
//
// This file was made in part with generative AI.
//
// This program was produced under U.S. Government contract 89233218CNA000001 for Los
// Alamos National Laboratory (LANL), which is operated by Triad National Security, LLC
// for the U.S. Department of Energy/National Nuclear Security Administration. All rights
// in the program are reserved by Triad National Security, LLC, and the U.S. Department
// of Energy/National Nuclear Security Administration. The Government is granted for
// itself and others acting on its behalf a nonexclusive, paid-up, irrevocable worldwide
// license in this material to reproduce, prepare derivative works, distribute copies to
// the public, perform publicly and display publicly, and to permit others to do so.
//========================================================================================

// Launcher for riot. The coordinate system is a compile-time choice, so there is one
// executable per coordinate system (riot-cartesian, riot-cylindrical, riot-spherical).
// This program determines <riot>/coordinates the same way parthenon determines input
// parameters and then exec's the matching executable:
//   1. the input embedded in the restart file (-r or -a), if any
//   2. overlaid by the input file (-i), if any
//   3. overlaid by command line overrides of the form block/key=value
// If none of these set it, the launcher warns and uses cartesian. Executables are found
// relative to the location of this program, never through PATH, so an install tree can be
// moved freely.

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include <limits.h>
#include <unistd.h>
#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#ifdef RIOT_LAUNCHER_HAVE_HDF5
#include <hdf5.h>
#endif

namespace {

[[noreturn]] void Die(const std::string &msg) {
  std::fprintf(stderr, "riot: %s\n", msg.c_str());
  std::exit(1);
}

std::string Trim(const std::string &s) {
  const char *ws = " \t\r\n";
  auto b = s.find_first_not_of(ws);
  if (b == std::string::npos) return "";
  auto e = s.find_last_not_of(ws);
  return s.substr(b, e - b + 1);
}

// Every MPI rank runs its own launcher, before MPI is initialized. Use the environment
// set by the common MPI launchers so that warnings are only printed once.
bool IsRootRank() {
  for (const char *name :
       {"OMPI_COMM_WORLD_RANK", "PMIX_RANK", "PMI_RANK", "PALS_RANKID", "SLURM_PROCID"}) {
    const char *rank = std::getenv(name);
    if (rank != nullptr && std::atoi(rank) != 0) return false;
  }
  return true;
}

// Absolute, symlink-resolved path of this executable
std::string SelfPath() {
  char buf[PATH_MAX];
#ifdef __APPLE__
  uint32_t size = sizeof(buf);
  char tmp[PATH_MAX];
  if (_NSGetExecutablePath(tmp, &size) != 0 || !realpath(tmp, buf))
    Die("could not determine the location of the launcher");
#else
  ssize_t n = readlink("/proc/self/exe", buf, sizeof(buf) - 1);
  if (n < 0) Die("could not determine the location of the launcher");
  buf[n] = '\0';
  char resolved[PATH_MAX];
  if (!realpath(buf, resolved)) Die("could not resolve the launcher path");
  std::strcpy(buf, resolved);
#endif
  return buf;
}

std::string DirName(const std::string &p) {
  auto pos = p.find_last_of('/');
  if (pos == std::string::npos) return ".";
  return pos == 0 ? "/" : p.substr(0, pos);
}

// Parse parthenon-style input text, storing "block/key" -> value
void ParseInput(const std::string &text, std::map<std::string, std::string> &params) {
  std::istringstream is(text);
  std::string line, block;
  while (std::getline(is, line)) {
    auto hash = line.find('#');
    if (hash != std::string::npos) line.erase(hash);
    line = Trim(line);
    if (line.empty()) continue;
    if (line.front() == '<') {
      auto close = line.find('>');
      if (close == std::string::npos) continue;
      block = Trim(line.substr(1, close - 1));
      continue;
    }
    auto eq = line.find('=');
    if (eq == std::string::npos) continue;
    params[block + "/" + Trim(line.substr(0, eq))] = Trim(line.substr(eq + 1));
  }
}

std::string ReadFile(const std::string &fname) {
  std::ifstream f(fname);
  if (!f) Die("could not open input file '" + fname + "'");
  std::stringstream ss;
  ss << f.rdbuf();
  return ss.str();
}

std::string ReadRestartInput(const std::string &fname) {
#ifdef RIOT_LAUNCHER_HAVE_HDF5
  if (access(fname.c_str(), R_OK) != 0)
    Die("could not read restart file '" + fname + "'");
  H5Eset_auto(H5E_DEFAULT, nullptr, nullptr); // report errors ourselves
  hid_t file = H5Fopen(fname.c_str(), H5F_ACC_RDONLY, H5P_DEFAULT);
  if (file < 0) Die("could not open restart file '" + fname + "' as HDF5");
  hid_t grp = H5Gopen(file, "/Input", H5P_DEFAULT);
  hid_t attr = grp < 0 ? -1 : H5Aopen(grp, "File", H5P_DEFAULT);
  if (attr < 0) Die("restart file '" + fname + "' has no embedded input (/Input/File)");
  hid_t type = H5Aget_type(attr);
  std::string result;
  if (H5Tis_variable_str(type) > 0) {
    char *str = nullptr;
    // reading with the file's own type avoids ascii/utf-8 conversion problems
    if (H5Aread(attr, type, &str) < 0)
      Die("could not read /Input/File in '" + fname + "'");
    if (str) result = str;
    H5free_memory(str);
  } else {
    std::vector<char> buf(H5Tget_size(type) + 1, '\0');
    if (H5Aread(attr, type, buf.data()) < 0)
      Die("could not read /Input/File in '" + fname + "'");
    result = buf.data();
  }
  H5Tclose(type);
  H5Aclose(attr);
  H5Gclose(grp);
  H5Fclose(file);
  return result;
#else
  (void)fname;
  Die("this launcher was built without HDF5 and cannot read restart files");
#endif
}

} // namespace

int main(int argc, char *argv[]) {
  std::string input_file, restart_file;
  std::vector<std::string> overrides;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    // -a (analyze) also takes a restart file
    if ((arg == "-i" || arg == "-r" || arg == "-a") && i + 1 < argc) {
      (arg == "-i" ? input_file : restart_file) = argv[++i];
    } else if (!arg.empty() && arg[0] != '-' && arg.find('=') != std::string::npos &&
               arg.find('/') != std::string::npos) {
      overrides.push_back(arg);
    }
  }

  // Same precedence as parthenon: restart, then -i, then command line
  std::map<std::string, std::string> params;
  if (!restart_file.empty()) ParseInput(ReadRestartInput(restart_file), params);
  if (!input_file.empty()) ParseInput(ReadFile(input_file), params);
  for (const auto &o : overrides) {
    auto eq = o.find('=');
    params[Trim(o.substr(0, eq))] = Trim(o.substr(eq + 1));
  }

  std::string coords = "cartesian";
  auto it = params.find("riot/coordinates");
  if (it != params.end()) {
    coords = it->second;
  } else if ((!input_file.empty() || !restart_file.empty()) && IsRootRank()) {
    std::fprintf(
        stderr, "riot: warning: <riot>/coordinates is not set, so the cartesian "
                "executable will be used. Set it to cartesian, cylindrical, or spherical "
                "to silence this warning.\n");
  }
  if (coords != "cartesian" && coords != "cylindrical" && coords != "spherical") {
    Die("<riot>/coordinates = '" + coords +
        "' is not one of cartesian, cylindrical, spherical");
  }

  // <prefix>/<bindir>/riot -> <prefix>/<libexec>/riot-<coords>
  char prefix_buf[PATH_MAX];
  const std::string to_prefix = DirName(SelfPath()) + "/" RIOT_LAUNCHER_BIN_TO_PREFIX;
  if (!realpath(to_prefix.c_str(), prefix_buf))
    Die("could not resolve the install prefix '" + to_prefix + "'");
  const std::string prefix = prefix_buf;
  const std::string exe = prefix + "/" RIOT_LAUNCHER_LIBEXEC_DIR "/riot-" + coords;
  if (access(exe.c_str(), X_OK) != 0) {
    Die("coordinates = " + coords + " requires '" + exe +
        "', which was not found or is not executable. Is the install tree intact?");
  }

  std::vector<char *> args(argv, argv + argc);
  args[0] = const_cast<char *>(exe.c_str());
  args.push_back(nullptr);
  execv(exe.c_str(), args.data());
  Die("failed to execute '" + exe + "': " + std::strerror(errno));
}
