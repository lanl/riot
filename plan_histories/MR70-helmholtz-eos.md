# Proposed changes: Helmholtz EOS with per-cell composition

Generated with agentic AI (Claude Code). Records the implemented plan, the design
choices with their alternatives, and where the work departed from earlier plans.

## Goal

Make singularity-eos' `Helmholtz` EOS usable in RIOT, with both a fixed composition
(no isotopes) and a composition that follows the isotopes (advection, TN burn),
while adding no cost to runs without Helmholtz.

## Changes

### singularity-eos (`riot_singularity_helmholtz.patch`, upstream branch `helmeos-getaz-default`)

- `Helmholtz` stores a default `MeanAtomicProperties AZbar_` (optional trailing
  argument on all constructors; copied in `GetOnDevice`, checked in `CheckParams`,
  printed in `PrintParams`).
- Abar/Zbar are read through `GetAZ_`: default first, then `SafeGet` from the lambda.
  Previously `SafeMustGet` made them mandatory (static assert for type-indexed
  lambdas, abort for `nullptr`). `MeanAtomicMass()/Number()` return the default.
- Fix: the temperature root find used an uninitialized initial guess when the lambda
  has no log-temperature cache; it now falls through to the analytic guess.
- Upstream extras (not in the RIOT patch): test scenario, `models.rst`/`fortran.rst`
  docs, CHANGELOG, plan history. C/Fortran and Python interfaces unchanged (no EOS
  exposes `MeanAtomicProperties` there).
- RIOT's CMake applies the patch at configure time (reverse-check detects an applied
  patch; fatal error if it neither applies nor is applied). Requesting
  `SINGULARITY_USE_HELMHOLTZ` without `RIOT_ENABLE_HDF5` is a configure error.

### RIOT

1. `eos_riot.cpp`: Helmholtz block with options `radiation`, `gas`, `coulomb`,
   `ionized`, `degenerate` (copy-paste key bug fixed), default composition from
   `mean_atomic_mass/number` passed to the constructor.
2. `materials`: cache fields `cm::abar_cache`, `cm::znuc_cache` (allocated for all
   materials if any EOS `NeedsLambda<MeanAtomicMass/Number>`); flat isotope tables
   `d./h.Isotope A/Z/offset` (from `<isotope_data>`, else ZAID with warning;
   natural-element/isomer ZAIDs rejected); guard: Helmholtz materials single-phase,
   no ionization; `IsoPropsParams` + `GetIsoPropsParams`.
3. `fill_shared_derived.cpp`: `FillAZCacheBlock`, fused into `FillInteriorDerived`
   (interior, before PTE) and `PostCommsFillDerived` (entire, before EOS calls).
   `Abar = rho/Σ(iso/A)`, `Z = Σ(iso Z/A)/Σ(iso/A)`; materials without isotopes or
   empty cells use `eos.MeanAtomicMass()/Number()`. Only materials whose EOS needs it
   are filled. `ccmat::iso` comes from a separate pack.
4. `eos_riot.hpp`: `LambdaIndexerSingle`/`SingleCoord` return the caches by value
   (read-only); new `LambdaIndexerAZ(abar, znuc)`; `LambdaIndexerSimple` unchanged.
5. Packs: cache fields added to every pack that builds a `Single`/`SingleCoord`/
   `Multi` indexer (hydro, PTE closures, ionization, radiation diffusion, pgens).
6. `regions`: 1T `set_cell_conserved` evaluates the EOS with
   `cell_composition(...)` (per-cell isotope mass fractions, else EOS default) for
   `rhoT`, `rhoP`, `PT`.
7. Isotope advection without TN: `Materials::FillIsotopeFractions` (moved unchanged
   from `TNBurn::FillDerived`, which now calls it) fills `phase_rho_sum`,
   `phase_fraction` (if allocated) and `cm::iso`. Without TN it is the materials
   `FillDerived`, and `phase_rho_sum` is allocated for all materials, only if
   isotopes are tracked.
8. Test `hydro/helmholtz_contact` (`inputs/helmholtz_contact.py --composition
   {uniform,jump}`): contact advection with a density step (fixed composition) and
   with a He-4/C-12 composition step (uniform density). Checks initial pressure
   equilibrium, uniform P and v, mass, and the density/He profile at half and full
   crossing. Tolerances per variant, rounded up from a reference run at nx = 64
   (12-50 % margin). Skips (logged)
   without `-DSINGULARITY_USE_HELMHOLTZ=ON`.
9. Docs: `materials.rst` (Helmholtz section, isotopes, fields), `regions.rst`
   (`c_m_iso`), `tnburn.rst`, `building.rst` (option, HDF5 requirement, patch), `programmer_guide.rst`
   (lambda composition, pack rule).

## Design choices

| Choice | Taken | Alternatives |
|---|---|---|
| Where Abar/Z come from | Optional lambda input with EOS default (upstream change) | Required lambda input (original singularity): every indexer, pack and lambda-free call site in RIOT must supply them |
| `NeedsLambda<MeanAtomic*>` | Unchanged (`true`), used for allocation | `false` ("optional"); RIOT would need its own trigger |
| Cache allocation | All materials if any EOS needs it | Helmholtz-only: breaks sparse-pack slot alignment |
| Cache fill | Fused into both fill-derived kernels; recompute ghosts from `ccmat::iso` | Separate kernel; `FillGhost` on the caches |
| Fixed-composition values | `eos.MeanAtomicMass()/Number()` | Per-EOS constant arrays re-read from the input (removed) |
| Normalization | `rho/Σ(iso/A)` | `Σiso/Σ(iso/A)` (needs scratch) |
| Isotope A without data file | ZAID mass number, warning | Require `<isotope_data>` |
| Indexer accessors | By value; packs must contain caches (compile-time enforced) | Accessors conditional on pack contents (silent fallback) |
| pgen composition | Separate `LambdaIndexerAZ` | Optional Abar/Z in `LambdaIndexerSimple` (needs a "set" flag); post-pgen correction; require `rhoe` |
| `LambdaIndexerAZ` ionization key | Returns Z (needed to compile with IdealElectrons/ZSplit; unreachable at runtime) | Real zbar argument |
| Isotope advection without TN | Move fill to materials, TN calls it | Duplicate in materials; require TN |
| Helmholtz build | Opt-in flag, loud skip in the test | On with HDF5 (longer compile for all); fail instead of skip |
| Helmholtz + ionization | Forbidden | 2T split needs an electron-only Helmholtz upstream and has two Z's, non-splittable Coulomb terms, no ionization energy |

## Departures from earlier plans

- First approach kept Helmholtz' mandatory lambda and threaded Abar/Z through
  RIOT: per-EOS constants, `LambdaIndexerSimple` with composition and a `has_az_`
  flag, and lambdas for all lambda-free pgen calls. Replaced by the upstream default
  composition; the constants and the `LambdaIndexerSimple` changes were reverted.
- The fill was first planned as a separate function at the start of
  `PostCommsFillDerived`; the PTE closure in `FillInteriorDerived` is the first EOS
  call, so the fill was fused into both kernels.
- `ccmat::iso` was first added to the main fill packs; that misaligns
  `make_sparse_pack_view` slots (undefined behavior), so it moved to its own pack.
- Isotopes were assumed to be advected without TN; the test showed they were not
  (`cm::iso` was only filled by TN), which led to change 7.
- The test first compared only initial and final state (one full crossing), which
  cannot detect a profile that does not move; half-crossing checks were added.

## User caveats

- Helmholtz: single-phase only, no ionization (two-temperature model, electron
  conduction, lasers); forces general PTE; disable `radiation` with RIOT radiation.
- ZAID masses are mass numbers (up to ~0.8 % off for light isotopes).
- Only `region_pgen` initializes with the per-cell composition; other pgens use
  the default, so `mean_atomic_*` must match the isotope mix there.
- Overlapping regions with different compositions of the same material: small
  initial mismatch in mixed cells.
- `GuessCellVolumeFractions` uses the previous stage's composition (guess only).
- Test tolerances are tight (12-50 % above the reference run) and specific to
  nx = 64, rk2, PLM, cfl 0.8; the initial-pressure check (5e-13, measured 4.3e-13)
  may need loosening on other platforms.
- The patch must be applied to the singularity-eos submodule until merged upstream.
