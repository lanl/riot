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
and the bulk pressure is set by the equilibrium closure of
Section :ref:`sec:hydro-pte`.

Conservation Laws
~~~~~~~~~~~~~~~~~

The quantities that are actually integrated in time (advected with the
interface fluxes) are the per-material cell-volume-averaged densities
:math:`\bar\rho_m` and the *bulk* momentum and total energy. These
obey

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
the standard compressible Euler form. Note that there is *no*
independent per-material energy equation: only the bulk total energy
is transported, and the individual material energies are recovered
each step from the equilibrium closure below.

The bulk quantities appearing above (:math:`\rho`, :math:`\vec{v}`,
:math:`p`, :math:`u`, :math:`\mathsf{s}`) are aggregated from the
per-material states after each update according to the rules in
Section :ref:`sec:permat-bulk`: :math:`\rho` and the volumetric
internal energy :math:`u` are cell-averaged sums over materials,
:math:`\mathsf{s}` is a volume-fraction-weighted sum, and :math:`p`
(with :math:`T`) is the common equilibrium value from the PTE closure
below.

.. _`sec:hydro-pte`:

Pressure–Temperature Equilibrium (PTE)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The closure that determines the volume fractions :math:`f_m` and the
material states is pressure–temperature equilibrium. Given the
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

.. _`sec:hydro-mhd`:

Magnetohydrodynamics
--------------------

Setting ``mhd = true`` in the ``<hydro>`` block extends the solver to
ideal MHD. The magnetic field :math:`\vec{B}` is in Heaviside–Lorentz
units, so the magnetic pressure is :math:`B^2/2`, with no factors of
:math:`4\pi` or :math:`\mu_0`. A field :math:`\vec{B}_G` given in Gaussian units
enters as :math:`\vec{B} = \vec{B}_G/\sqrt{4\pi}`. With the magnetic
terms the momentum and energy equations become

.. math::

     \frac{\partial \left(\rho\vec{v}\right)}{\partial t}
       + \nabla\!\cdot\!\left[\rho\vec{v}\otimes\vec{v}
       + \left(p + \tfrac{1}{2}B^2\right)\mathsf{I}
       - \vec{B}\otimes\vec{B} - \mathsf{s}\right] &= \vec{0}, \\[2pt]
     \frac{\partial E}{\partial t}
       + \nabla\!\cdot\!\left[\left(E + p + \tfrac{1}{2}B^2\right)\vec{v}
       - \left(\vec{v}\!\cdot\!\vec{B}\right)\vec{B}
       - \mathsf{s}\!\cdot\!\vec{v}\right] &= 0, \\[2pt]
     \frac{\partial \vec{B}}{\partial t} + \nabla\!\times\!\vec{\mathcal{E}} &= \vec{0},
       \qquad \vec{\mathcal{E}} = -\vec{v}\times\vec{B},

where the total energy now includes the magnetic energy, :math:`E = u +
\tfrac{1}{2}\rho|\vec{v}|^2 + \tfrac{1}{2}B^2`. The bulk internal
energy passed to the PTE closure is recovered by subtracting both the
kinetic and the magnetic energy. The material densities, volume
fractions and the PTE closure are handled exactly as in the hydro case.

**Constrained transport.** The evolved field is face-centered:
``ccbulk::bfield`` stores the component normal to each cell face. It is
updated with constrained transport: the EMF
:math:`\vec{\mathcal{E}}` lives on cell edges, and each face is updated
by the circulation of :math:`\vec{\mathcal{E}}` around its boundary
(Stokes' theorem). This keeps the discrete divergence of
:math:`\vec{B}` at round-off for all time. The edge EMFs are built
from the face EMFs returned by the Riemann solver with the upwind
corner integration of Gardiner & Stone (2005). The upwind direction at
each face is chosen from the mass flux with the continuous weight of
Athena++. The EMFs are stored as the edge fluxes of ``bfield``, so
Parthenon's flux correction keeps them consistent across fine/coarse
boundaries.

**Riemann solver and reconstruction.** MHD always uses the HLLD
solver. Any other ``riemann`` choice is replaced by ``hlld`` with a
warning, and ``hlld`` without ``mhd`` is an error. The cell-centered
field ``ccbulk::bcc`` (the average of the face fields) is reconstructed
with the other bulk primitives, using the same ``recon`` and
``plm_slope_limit``. The field component normal to a face is not
reconstructed: both sides of the Riemann problem use the face value
from ``bfield``. The corner integration needs face EMFs one cell
beyond the block interior in each transverse direction, so MHD needs
one more ghost cell than the same reconstruction in pure hydro. The
time step uses the fast magnetosonic speed in each direction.

**Geometry and refinement.** MHD runs in ``UniformCartesian`` and
``UniformCylindrical`` coordinates. The CT update uses the true edge
lengths and face areas, and in cylindrical coordinates the
cell-centered field is interpolated to the cell centroid. The
magnetic contributions to the geometric source terms (the
:math:`r`-momentum term :math:`\tfrac{1}{2}(B_r^2 + B_z^2 - B_\phi^2)/r`
and the corresponding :math:`B_r B_\phi` term in the :math:`\phi`-momentum) are
included. With static or adaptive refinement, new fine faces are filled
with the divergence-preserving prolongation of Tóth & Roe (2002), and
coarse faces are restricted by area averaging. MHD cannot be combined
with material strength, ionization, radiation transport or the BHR mix
model. Sparse physics is turned off automatically when MHD is enabled.

**Resistivity.** A magnetic diffusivity ``resistivity`` :math:`\eta > 0`
(length\ :sup:`2`/time, constant) adds Ohmic resistivity,

.. math::

     \frac{\partial \vec{B}}{\partial t} + \nabla\!\times\!\left(\vec{\mathcal{E}}
       + \eta\vec{J}\right) = \vec{0}, \qquad \vec{J} = \nabla\!\times\!\vec{B}.

The current :math:`\vec{J}` lives on the cell edges, as the circulation of the
face field around each edge divided by the area it encloses, so the resistive
EMF :math:`\eta\vec{J}` goes through the same constrained transport update
and flux correction as the ideal EMF, and :math:`\nabla\!\cdot\!\vec{B}` stays at
round-off. No energy source is needed: the total energy includes
:math:`\tfrac{1}{2}B^2`, so the magnetic energy lost becomes internal energy
and the total energy is conserved. ``resistivity_mode`` chooses the time
integration:

- ``explicit`` (default) adds :math:`\eta\vec{J}` to the edge EMFs in each
  stage of the integrator. The time step is limited to
  :math:`\mathrm{cfl}/\sum_d 2\eta/\Delta x_d^2` as well as by the fast speed.
- ``implicit`` takes an operator-split backward Euler step after each
  hydro step, with no resistive time step limit. It solves

  .. math::

       \left[\mathsf{I} + \Delta t\left(\nabla\!\times\eta\nabla\!\times
         - \nabla\eta\nabla\!\cdot\right)\right]\vec{B}^* = \vec{B}^n

  for the face field :math:`\vec{B}^*` (``Resistivity::bfield``), then sets the
  edge EMF to :math:`\eta\nabla\!\times\!\vec{B}^*` and updates
  :math:`\vec{B}^{n+1} = \vec{B}^n - \Delta t\,\nabla\!\times\!(\eta\nabla\!\times\!\vec{B}^*)`
  by constrained transport. The grad-div term vanishes for a divergence-free
  field and makes the operator :math:`\mathsf{I} - \eta\Delta t\nabla^2` for
  constant :math:`\eta`, which multigrid handles well. Because the final update
  is constrained transport, :math:`\nabla\!\cdot\!\vec{B}` stays at round-off
  whatever the solver tolerance. The solver is BiCGSTAB preconditioned by
  geometric multigrid, so ``parthenon/mesh/multigrid = true`` is required. Its
  options (``max_iterations``, ``residual_tolerance``, the multigrid
  smoother, ...) go in the ``<hydro/resistivity_solver_params>`` block. With
  mesh refinement, ``parthenon/mesh/base_block_coarsenings = 1`` lets
  multigrid coarsen below the root grid and reduces the iteration count.

Both modes work in cylindrical coordinates, where the faces on the axis have
zero area and are left unchanged. The solve uses the mesh boundary conditions
of ``bfield``.

**Initial conditions.** The field is set from one of two optional
methods of the Python class named in the ``<regions>`` block
(Chapter :ref:`chap:python`). Both fill an :math:`(N,3)` output array
in place:

- ``f_b_vector_potential(self, pos, a)`` returns the vector potential
  :math:`\vec{A}` at the cell edge centers. ``bfield`` is set to its
  discrete curl, so the initial :math:`\nabla\!\cdot\!\vec{B}` is zero to
  round-off. This is the preferred method.
- ``f_b_bfield(self, pos, b)`` returns :math:`\vec{B}` at the face
  centers; each face keeps its normal component. Initialization stops
  with an error unless the resulting discrete
  :math:`\nabla\!\cdot\!\vec{B}` vanishes to round-off. This suits fields
  that are uniform, or vary only along the face directions.

Without either method :math:`\vec{B} = 0`. Positions and vector components
follow the same Cartesian convention as the other state setters: in
cylindrical coordinates ``self.x``, ``self.y`` and ``self.z`` index the
:math:`r`, :math:`\phi` and :math:`z` components. The magnetic energy of
the initial field is added to the total energy automatically.

**Diagnostics.** The history file gains the total magnetic energy
``ME`` and the maximum of :math:`|\nabla\!\cdot\!\vec{B}|\,\Delta x`
(``max_divB_dx``, with :math:`\Delta x` the smallest width of each
cell), which should stay at round-off. With implicit resistivity it also
records ``resistivity_iterations``, the BiCGSTAB iterations of the latest
resistive solve. The cell-centered
field ``ccbulk::bcc`` and the divergence ``ccbulk::divb`` can be added
to the HDF5 outputs.

**Example decks.** ``inputs/mhd/`` holds the Brio–Wu shock tube
(``brio_wu.py``), the Orszag–Tang vortex (``orszag_tang.py``), field
loop advection in 2D and 3D (``field_loop.py``, ``--3d`` for the loop
inclined to the grid of Gardiner & Stone 2008), and two cylindrical
problems: field loop advection in :math:`r`–:math:`z`
(``field_loop_rz.py``) and a rotating magnetized pinch equilibrium
(``rotating_pinch.py``). The resistive decay of a force-free field
(``resistive_decay.py``) and of toroidal or poloidal modes in
:math:`r`–:math:`z` (``resistive_rz.py``) take ``--eta`` and ``--implicit``.
Each deck takes ``--help``.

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
     - Riemann solver (the table below). Forced to ``hlld`` when ``mhd`` is set.
   * - mhd
     - bool
     - ``false``
     - Evolve the ideal MHD equations with constrained transport
       (Section :ref:`sec:hydro-mhd`).
   * - resistivity
     - Real
     - ``0``
     - Magnetic diffusivity :math:`\eta` (Ohmic resistivity), in length\ :sup:`2`/time.
       MHD only.
   * - resistivity_mode
     - string
     - ``explicit``
     - ``explicit`` resistive EMF, or an operator-split ``implicit`` backward
       Euler step, which needs ``parthenon/mesh/multigrid = true``.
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
     - Minimum allowed temperature (K).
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

The hydro packqage registers the bulk fields listed in the table
below. The two independent, conserved fields (``momentum`` and
``total_material_energy``) are transported with fluxes; the remaining
bulk fields are derived and single-copy. Per-material fields are
registered by the materials package (Chapter :ref:`chap:materials`).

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
   * - ccbulk::total_material_energy
     - :math:`E`
     - 1
     - Cell, Independent, Intensive, Conserved, WithFluxes; bulk total energy density :math:`E=u+\tfrac{1}{2}\rho|\vec{v}|^2`.
   * - ccbulk::velocity
     - :math:`\vec{v}`
     - 3
     - Cell, Intensive, Vector, Derived, OneCopy, FillGhost; bulk velocity.
   * - ccbulk::pressure
     - :math:`p`
     - 1
     - Cell, Intensive, Derived, OneCopy, FillGhost; bulk pressure.
   * - ccbulk::temperature
     - :math:`T`
     - 1
     - Cell, Intensive, Derived, OneCopy, FillGhost, ForceRemeshComm, Restart; temperature.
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
   * - ccbulk::bfield
     - :math:`\vec{B}\!\cdot\!\hat{n}`
     - —
     - Face, Independent, WithFluxes, FillGhost, Vector; face-normal magnetic field (MHD only). The edge fluxes hold the EMFs.
   * - Resistivity::bfield
     - :math:`\vec{B}^*\!\cdot\!\hat{n}`
     - —
     - Face, Derived, WithFluxes, FillGhost, Vector, GMGRestrict, GMGProlongate, OperatorSplit; unknown of the implicit resistive solve (implicit resistivity only). The edge fluxes hold :math:`\eta\nabla\!\times\!\vec{B}^*`.
   * - ccbulk::bcc
     - :math:`\vec{B}`
     - 3
     - Cell, Intensive, Vector, Derived, OneCopy; cell-centered magnetic field (MHD only).
   * - ccbulk::divb
     - :math:`\nabla\!\cdot\!\vec{B}`
     - 1
     - Cell, Derived, OneCopy; discrete divergence of the field (MHD only, diagnostic).

Example
-------

A minimal hydro configuration using PLM reconstruction and the HLLC solver:

.. code:: python

   riot.input("hydro", recon="plm", riemann="hllc", cfl=0.8)
   riot.input("physics", strength=False, ionization=False)
