.. _`chap:hydro`:

Hydrodynamics
=============

The ``hydro`` package integrates the multi-material compressible Euler
equations in conservative form. It is the core solver of RIOT: it
performs reconstruction, evaluates interface fluxes with a Riemann
solver, and applies the geometric source terms of curvilinear
coordinates. It couples to the material strength, level-set,
ionization, gravity, and other packages when those are enabled.

Governing Equations
-------------------

RIOT treats each cell as containing one or more materials. Before
writing the conservation laws we fix the per-material decomposition
and its notation; the per-material/bulk conventions used throughout
are defined in Section :ref:`sec:permat-bulk`.

Amagat (Volume-Additive) Closure
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Each material :math:`m` carries a cell-volume-averaged density
:math:`\bar\rho_m` (``ccmat::rho``, its mass per unit *cell* volume)
and a volume fraction :math:`f_m`
(Section :ref:`sec:permat-bulk`). RIOT uses the Amagat volume-additive
closure, which assumes the materials occupy *distinct* sub-volumes of
the cell — they do not interpenetrate, so no two materials share the
same physical volume. Their volumes then partition the cell and sum to
fill it,

.. math::

     \sum_m f_m = 1 .

The physical (material-averaged) density is :math:`\rho_m = \bar\rho_m
/ f_m` (``cm::rho``), and the bulk density is the sum of the
cell-volume-averaged densities,

.. math::

     \rho= \sum_m \bar\rho_m = \sum_m f_m\,\rho_m .

The bulk volumetric internal energy :math:`u` (internal energy per
unit cell volume) is the sum over materials of the per-material
internal-energy densities,

.. math::

     u = \sum_m \bar\rho_m\,e_m ,

where :math:`e_m` is the specific internal energy of material
:math:`m`. The bulk velocity is :math:`\vec{v}= (\rho\vec{v})/\rho`,
and the closure determines the bulk pressure from the material states.

Conservation Laws
~~~~~~~~~~~~~~~~~

For a common velocity, the conservation laws for material mass, bulk
momentum and total energy are

.. math::

     \frac{\partial \bar\rho_m}{\partial t} + \nabla\!\cdot\!\left(\bar\rho_m\vec{v}\right) &= 0,
       \qquad m = 1,\dots,N_{\text{mat}}, \\[2pt]
     \frac{\partial \left(\rho\vec{v}\right)}{\partial t}
       + \nabla\!\cdot\!\left(\rho\vec{v}\otimes\vec{v}+ p\,\mathsf{I} - \mathsf{s}\right)
       &= \vec{0}, \\[2pt]
     \frac{\partial E}{\partial t}
       + \nabla\!\cdot\!\left[\left(E + p\right)\vec{v}- \mathsf{s}\!\cdot\!\vec{v}\right]
       &= 0,

where :math:`\vec{v}` is the single velocity common to all materials
in the cell, :math:`p` the bulk pressure, :math:`E = u +
\tfrac{1}{2}\rho|\vec{v}|^2` the total energy density (the sum of the
bulk volumetric internal energy :math:`u` and the kinetic energy
density), and :math:`\mathsf{s}` the *bulk* deviatoric stress
tensor. Other packages contribute source terms to the right-hand sides
above when enabled — for example the gravitational body force of
Chapter :ref:`chap:gravity`. Each material partial density is advected
by the common Riemann velocity from the bulk solver. The deviatoric
stress is present only when the material strength package is active
(Chapter :ref:`chap:strength`); it is itself an aggregate of the
per-material deviatoric stresses, :math:`\mathsf{s}=\sum_m
f_m\mathsf{s}_m`, and for pure hydrodynamics
:math:`\mathsf{s}=\vec{0}`, reducing the momentum/energy equations to
the standard compressible Euler form. RIOT advects the volume fractions with the
interface velocity. The general PTE solver uses
these fractions as initial guesses and normalizes them over the active
materials.

The bulk quantities appearing above (:math:`\rho`, :math:`\vec{v}`,
:math:`p`, :math:`u`, :math:`\mathsf{s}`) are aggregated from the
per-material states after each update according to the rules in
Section :ref:`sec:permat-bulk`: :math:`\rho` and the volumetric
internal energy :math:`u` are cell-averaged sums over materials,
and :math:`\mathsf{s}` is a volume-fraction-weighted sum. At full
equilibrium the PTE closure determines the common pressure and
temperature. With ionization these are ion quantities, and the bulk
pressure also includes the electron contribution.

.. _`sec:hydro-pte`:

Pressure–Temperature Equilibrium (PTE)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When both pressure and thermal relaxation are instantaneous, RIOT
applies pressure–temperature equilibrium directly. Given the
per-material cell-volume-averaged densities :math:`\bar\rho_m` and the
bulk volumetric internal energy :math:`u`, RIOT solves for a common
equilibrium pressure :math:`p` and temperature :math:`T` together with
the volume fractions :math:`f_m` subject to

.. math::

     p_m(\rho_m, T) &= p \quad \text{for all } m
       &&\text{(pressure equilibrium)}, \\
     T_m &= T \quad \text{for all } m
       &&\text{(temperature equilibrium)}, \\
     \sum_m f_m &= 1
       &&\text{(volume additivity)}, \\
     u &= \sum_m \bar\rho_m\,e_m(\rho_m, T)
       &&\text{(energy consistency)},

where each material’s pressure :math:`p_m(\rho_m, T)` and specific
internal energy :math:`e_m(\rho_m, T)` are provided by its equation of
state through ``singularity-eos``. In equilibrium every material
shares the same pressure :math:`p` and temperature :math:`T`, so the
common :math:`p` is the bulk pressure carried by the momentum and
energy equations. This root-finding problem is handled by the
``singularity-eos`` ``PTESolverRhoT`` closure; a fixed-temperature
solver is used as a fallback. For ideal-gas materials the equilibrium
admits a closed-form solution and is evaluated analytically.

Materials whose volume or mass fraction falls below a threshold are
removed from the cell (see ``vol_frac_thresh`` and
``mass_frac_thresh``).

Coupled material relaxation
~~~~~~~~~~~~~~~~~~~~~~~~~~~

RIOT evolves a total energy for each material and advects its volume
fraction. The bulk Riemann solver supplies one momentum flux and one
conservative total energy flux per face. The material update distributes
the work so the material energy changes sum to the conservative update.

All materials in a cell share one velocity. RIOT evolves the bulk
momentum and derives the velocity from the bulk density. When a material
falls below a threshold, it takes its share of momentum with it so the
remaining material keeps the same velocity.

The settings ``closure/pressure`` and ``closure/thermal`` each accept
``equilibrium`` (default), ``rate`` or ``frozen``.

* If both settings are at equilibrium, the closure sums the
  material energies, solves PTE directly and assigns the equilibrium
  energies to the surviving materials. Other combinations use the
  coupled relaxation solver, which also handles multiphase materials.
* With instantaneous thermal equilibrium and the ``stage`` schedule,
  radiation uses a single temperature for the implicit solve; otherwise it
  couples to each material's temperature. With ionization it couples to
  the electron temperature.

After each operator-split fluid update, and after initialization,
restart and mesh refinement, RIOT applies a zero-duration relaxation
before exchanging boundary data. It enforces the closures set to
equilibrium. Pressure equilibrium alone allows pressure work without
additional heat exchange. Thermal equilibrium alone redistributes energy
at fixed material volumes. When neither is in equilibrium, RIOT skips the
coupled solve and checks the state for any needed repairs. Finite-rate
exchange advances only during the integration stages, so finite-rate
components of an initial state start as given. Full PTE instead applies
the direct closure in every derived fill.

``closure/schedule`` is ``stage`` (default) for the behavior above, or
``cycle``. With ``cycle`` the closure acts once a cycle, after the fluid
update, the operator-split physics and mesh refinement, and before the
outputs and the timestep estimate: relaxation over the step, or direct
PTE. Between closures each derived fill takes every material's state
from its own volume fraction, density and energy, so the physics uses
separate material temperatures and, with ionization, the per-material
electron–ion coupling. Kinematic advection requires ``stage``.

With ionization, the electrons belong to the cell rather than to the
materials in both modes: each material energy holds its ion and kinetic
energy, and the bulk energy adds the electron internal energy density.
The all-equilibrium PTE closure uses the ion energies and the ion EOS to
enforce common ion pressure and temperature. In relaxation mode,
``closure/thermal`` must be ``frozen`` because electrons mediate heat
exchange, and pressure relaxation acts on the ions alone. The bulk
electron internal energy density stays fixed during the closure, also
when a material is removed from the cell. Equal ion pressures can leave different total material
pressures when electron pressures differ. In the integration stages each
material receives its mass share of the bulk work less the electron
work, and the ion pressure work of its volume change. With electron
entropy advection, the electron work is the change of the electron
energy that the entropy sets. Split electron
heating, such as conduction, radiation, burn products and the laser,
changes the electron energy alone. The face states limit each material's
ion and electron energy together, and the material fluxes then take the ions.

For material mass per cell volume :math:`b_m`, volume fraction :math:`a_m`,
specific energy :math:`e_m` and bulk modulus :math:`K_m`, the local
equations use stage weights :math:`w_p,w_T` between zero and one.

.. math::

   (1-w_p) K_m \frac{a_m-a_m^0}{a_m} + w_p(\pi-p_m) = 0,

.. math::

   (1-w_T) \left[e_m-e_m^0 + \pi \frac{a_m-a_m^0}{b_m}\right]
       + w_T c_{v,m}^0(T_m-\bar T) = 0.

Superscript zero denotes the state entering pressure and thermal relaxation.
The solve conserves total internal energy and unit volume. The mean
:math:`\bar T` uses weights :math:`b_m c_{v,m}^0`. At frozen pressure
the volumes are fixed and the pressure work vanishes. Frozen heat leaves
pressure work active. At unit weight the associated pressure or
temperature is common to all materials. When both weights vanish the
driver skips the solve. Single materials also bypass it.

The coupled solve first tries the requested pressure and heat weights.
If this fails, it searches smaller pressure weights at fixed heat weight
and retries the original target from converged states. Each attempt
starts from the same conserved input. If the full target remains
unresolved, RIOT keeps a verified solution at reduced pressure weight.
If no candidate passes, the driver enters the fallback ladder.

#. Restore the normalized advected volumes and the incoming material energies.
#. Repair cold materials at fixed density using energy above the floor.
   A lone remaining material may use the ordinary temperature floor.
#. Remove the lightest material and retry with the survivors.
#. Abort with cell diagnostics if no usable state remains.

The ladder has no PTE projection. A coarse pressure-work estimate on
linearly heated materials may initialize Newton for difficult tables.
The driver can only commit a solution of the coupled equations.

The solver rejects inputs and solutions above the maximum temperature
of a Spiner density-temperature table.
Density-energy tables always enforce their native energy limits.

For mixtures of density-temperature tables, a failed solve can restart
from a common temperature estimated by balancing the total energy at
fixed volumes. A second estimate searches the stable isotherms over the
native density range. Both estimates are initial guesses. The coupled
equations still use the original masses, energies and heat capacities.
For fixed volumes the same equations can also be retried directly in
specific energy. This avoids losing a small energy increment to the
round trip through a cold temperature table.

The solver orders materials by increasing partial density, breaking
ties by incoming volume fraction and energy, to limit sensitivity to
summation order. Temperature and heat capacity must be positive and
finite. Pressure and specific internal energy may have either sign.

Near a cold curve, rounding the internal energy can significantly alter
the temperature recovered by the EOS. After Newton converges, the solver
inverts the stored energies and reconstructs the common pressure and
capacity-weighted temperature. It checks conservation again and requires
the dimensionless heat residual to be below the larger of ``1.e-9``
and 32 machine epsilons. The pressure check uses half this limit to
allow for roundoff when reconstructing the mean pressure. This additional
check applies to reduced updates at the applied pressure weight as
well as full ones. A reduced pressure weight below machine epsilon is
retained only if at least one material's relative volume change exceeds
eight machine epsilons.

The driver stages total energies with kinetic and electron contributions
and recovers the specific energies using the same arithmetic as the
derived fields. If storage or volume normalization changes the candidate,
the driver rechecks the recovered state before committing. A failed
check restores the incoming state.

Geometric Source Terms
~~~~~~~~~~~~~~~~~~~~~~

For reduced-dimension curvilinear runs (1D spherical, 2D cylindrical),
the divergence operators above acquire geometric source terms that
RIOT applies explicitly. These are activated by the mesh geometry
rather than by a hydro parameter.

Numerical Method
----------------

Interface states are obtained by *reconstruction* of the primitive
variables and combined into fluxes by a *Riemann solver*. The
available reconstruction methods are listed in the table below and the
Riemann solvers in the table below. The stable time step is limited by
the CFL condition with the user-specified Courant number ``cfl``.

.. container::
   :name: tab:hydro-recon

   .. table:: Reconstruction methods (``recon``, ``vfrac_recon``).

      ========== ========= ==============================================
      **Option** **Order** **Description**
      ========== ========= ==============================================
      constant   1         Piecewise constant
      plm        2         Piecewise linear (MC limiter)
      ppm4       4         Piecewise parabolic (4th-order interpolation)
      weno5      5         Weighted essentially non-oscillatory (WENO5-Z)
      mp5        5         Monotonicity-preserving 5th-order
      ========== ========= ==============================================

.. container::
   :name: tab:hydro-riemann

   .. table:: Riemann solvers (``riemann``).

      ========== ====================================================
      **Option** **Description**
      ========== ====================================================
      hll        HLL solver; robust but more diffusive than HLLC
      hllc       HLLC (contact-restoring) solver; default
      chllc      Carbuncle-corrected HLLC (Minoshima & Miyoshi 2021)
      lhllc      Low-Mach and carbuncle-corrected HLLC (experimental)
      hlld       HLLD solver (Miyoshi & Kusano 2005); MHD only
      ========== ====================================================

When material strength is enabled, a strength-aware Riemann solver
that accounts for the deviatoric stress contribution is selected
automatically.

The extension to magnetohydrodynamics is described in Chapter
:ref:`chap:mhd`.

Input Parameters
----------------

All parameters below reside in the ``<hydro>`` block unless otherwise noted.

.. list-table:: Parameters in the ``<hydro>`` block.
   :class: wraptable
   :header-rows: 1
   :widths: 25 12 18 45

   * - Parameter
     - Type
     - Default
     - Description
   * - recon
     - string
     - ``plm``
     - Reconstruction method (the table below).
   * - vfrac_recon
     - string
     - ``=recon``
     - Reconstruction method used for volume fractions.
   * - plm_slope_limit
     - Real
     - ``1.99``
     - PLM slope limit :math:`\alpha \in [1, 2]` in
       :math:`\Delta q = \mathrm{minmod}(\Delta q_c, \alpha \min(|\Delta q_-|, |\Delta q_+|))`;
       1 is minmod, 2 is MC. Applies to the bulk flow variables and the
       cell-centered magnetic field. Values near 1 suppress post-shock
       oscillations, e.g. in MHD shock tubes.
   * - plm_slope_limit_mat
     - Real
     - ``1.5``
     - PLM slope limit of the material density and internal energy.
   * - plm_slope_limit_vfrac
     - Real
     - ``1.99``
     - PLM slope limit of the volume fractions.
   * - riemann
     - string
     - ``hllc``
     - Riemann solver (the table below). Forced to ``hlld`` with MHD (Chapter :ref:`chap:mhd`).
   * - cfl
     - Real
     - ``0.8``
     - Courant–Friedrichs–Lewy number for time-step control.
   * - lm_correction
     - bool
     - ``false``
     - Apply Thornber low-Mach correction (experimental).
   * - amr_interface
     - bool
     - ``true``
     - Refine on material interfaces when AMR is active.
   * - vol_frac_thresh
     - Real
     - ``1e-12``
     - Volume fraction below which a material is removed.
   * - mass_frac_thresh
     - Real
     - ``1e-12``
     - Mass fraction below which a material is excluded from PTE.
   * - temp_floor
     - Real
     - ``1.0``
     - Minimum allowed temperature.
   * - track_total_kinetic_energy
     - bool
     - ``false``
     - Record total kinetic energy in the history file.

Whether the hydro solver runs at all, and which extra terms it
evaluates, is governed by the package toggles in the ``<physics>``
block (Section :ref:`sec:physics-block`). In particular, ``hydro``
enables the solver itself; ``strength`` adds the deviatoric stress
:math:`\mathsf{s}` and its transport (Chapter :ref:`chap:strength`);
``gravity`` adds a gravitational body force
(Chapter :ref:`chap:gravity`); and ``ionization`` augments the
equation-of-state closure.

Registered Fields
-----------------

The hydro package registers the bulk fields listed below. Bulk momentum
and total energy carry conservative fluxes. RIOT derives bulk total energy
from the material energies and, in MHD, the magnetic field. The materials
package registers the sparse fields for each material (Chapter :ref:`chap:materials`).

.. list-table:: Fields registered by the hydro package.
   :class: wraptable
   :header-rows: 1
   :widths: 30 14 16 40
   :name: tab:hydro-fields

   * - Field
     - Symbol
     - Components
     - Metadata / description
   * - ccbulk::rho
     - :math:`\rho`
     - 1
     - Cell, Intensive, Conserved, Derived, OneCopy; bulk density :math:`\rho=\sum_m\bar\rho_m`.
   * - ccbulk::momentum
     - :math:`\rho\vec{v}`
     - 3
     - Cell, Independent, Intensive, Conserved, Vector, WithFluxes; bulk momentum.
   * - ccbulk::total_energy
     - :math:`E`
     - 1
     - Cell, Derived, Intensive, Conserved, WithFluxes. The MHD total includes magnetic energy.
   * - ccbulk::velocity
     - :math:`\vec{v}`
     - 3
     - Cell, Intensive, Vector, Derived, OneCopy, FillGhost; bulk velocity.
   * - ccbulk::pressure
     - :math:`p`
     - 1
     - Cell, Intensive, Derived, OneCopy; bulk pressure.
   * - ccbulk::temperature
     - :math:`T`
     - 1
     - Cell, Intensive, Derived, OneCopy, ForceRemeshComm, Restart; temperature.
   * - ccbulk::internal_energy
     - :math:`u`
     - 1
     - Cell, Intensive, Derived, OneCopy; bulk volumetric internal energy :math:`u=\sum_m\bar\rho_m e_m`.
   * - ccbulk::bulk_modulus
     - :math:`B`
     - 1
     - Cell, Intensive, Derived, OneCopy; bulk modulus.
   * - ccbulk::max_signal
     - —
     - 3
     - Cell, Derived, OneCopy, FillGhost, ForceRemeshComm, Restart; per-direction maximum signal speeds.
   * - ccbulk::face_signal
     - —
     - —
     - Face, Derived, Flux, OneCopy, CellMemAligned; face-centered signal speeds.

Example
-------

A minimal hydro configuration using PLM reconstruction and the HLLC solver:

.. code:: python

   riot.input("hydro", recon="plm", riemann="hllc", cfl=0.8)
   riot.input("physics", strength=False, ionization=False)
