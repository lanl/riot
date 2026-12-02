.. _`chap:mhd`:

Magnetohydrodynamics
====================

Setting ``mhd = true`` in the ``<physics>`` block extends the hydro
solver of Chapter :ref:`chap:hydro` to ideal MHD. The magnetic field
:math:`\vec{B}` is in Heaviside–Lorentz units, so the magnetic pressure
is :math:`B^2/2`, with no factors of :math:`4\pi` or :math:`\mu_0`. A
field :math:`\vec{B}_G` given in Gaussian units enters as :math:`\vec{B}
= \vec{B}_G/\sqrt{4\pi}`. With the magnetic terms the momentum and
energy equations become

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
\tfrac{1}{2}\rho|\vec{v}|^2 + \tfrac{1}{2}B^2`. The bulk internal energy
passed to the PTE closure is recovered by subtracting both the kinetic
and the magnetic energy. The material densities, volume fractions and
the PTE closure are handled exactly as in the hydro case.

Constrained Transport
---------------------

The evolved field is face-centered: ``ffbulk::bfield`` stores the
component normal to each cell face. It is updated with constrained
transport: the EMF :math:`\vec{\mathcal{E}}` lives on cell edges, and
each face is updated by the circulation of :math:`\vec{\mathcal{E}}`
around its boundary (Stokes' theorem). This keeps the discrete
divergence of :math:`\vec{B}` at round-off for all time. The edge EMFs
are built from the face EMFs returned by the Riemann solver with the
upwind corner integration of Gardiner & Stone (2005). The upwind
direction at each face is chosen from the mass flux with the continuous
weight of Athena++. The EMFs are stored as the edge fluxes of
``ffbulk::bfield``, so Parthenon's flux correction keeps them consistent
across fine/coarse boundaries.

Riemann Solver and Reconstruction
---------------------------------

MHD always uses the HLLD solver. Any other ``riemann`` choice is
replaced by ``hlld`` with a warning, and ``hlld`` without ``mhd`` is an
error. The cell-centered field ``ccbulk::bfield`` (the average of the
face fields) is reconstructed with the other bulk primitives, using the
same ``recon`` and ``plm_slope_limit``. The field component normal to a
face is not reconstructed: both sides of the Riemann problem use the
face value from ``ffbulk::bfield``. The corner integration needs face
EMFs one cell beyond the block interior in each transverse direction, so
MHD needs one more ghost cell than the same reconstruction in pure
hydro. The time step uses the fast magnetosonic speed in each direction.

Geometry and Refinement
-----------------------

MHD runs in ``UniformCartesian`` and ``UniformCylindrical`` coordinates.
The CT update uses the true edge lengths and face areas, and in
cylindrical coordinates the cell-centered field is interpolated to the
cell centroid. The magnetic contributions to the geometric source terms
(the :math:`r`-momentum term :math:`\tfrac{1}{2}(B_r^2 + B_z^2 -
B_\phi^2)/r` and the corresponding :math:`B_r B_\phi` term in the
:math:`\phi`-momentum) are included. With static or adaptive refinement,
new fine faces are filled with the divergence-preserving prolongation of
Tóth & Roe (2002), and coarse faces are restricted by area averaging.
MHD cannot be combined with material strength or the BHR mix model.
Radiation transport and multigroup diffusion only change the internal
energy, which the shared derived-state fill turns into a total energy that
includes :math:`B^2/2`, so they need no MHD-specific coupling. With ionization the electron energy is advected as in
hydro; conduction stays isotropic (it does not follow :math:`\vec{B}`). Sparse physics is turned off
automatically when MHD is enabled.

Resistivity
-----------

``physics/resistivity = true`` (with ``physics/mhd = true``) enables the
resistivity package, which adds Ohmic resistivity with the magnetic
diffusivity ``eta`` :math:`\eta > 0` of the ``<resistivity>`` block
(length\ :sup:`2`/time),

.. math::

     \frac{\partial \vec{B}}{\partial t} + \nabla\!\times\!\left(\vec{\mathcal{E}}
       + \eta\vec{J}\right) = \vec{0}, \qquad \vec{J} = \nabla\!\times\!\vec{B}.

The current :math:`\vec{J}` lives on the cell edges, as the circulation of the
face field around each edge divided by the area it encloses, so the resistive
EMF :math:`\eta\vec{J}` goes through the same constrained transport update
and flux correction as the ideal EMF, and :math:`\nabla\!\cdot\!\vec{B}` stays at
round-off. The total energy includes :math:`\tfrac{1}{2}B^2`, and its flux
gains the resistive Poynting flux :math:`\eta\vec{J}\times\vec{B}`, so the
total energy is conserved and the magnetic energy lost in each cell is
deposited there as the Ohmic heating :math:`\eta J^2`. On each face the
flux is built from the mean resistive EMF of the edges bounding the face and
the mean cell-centered field of the two cells, as in Athena++. The heating
goes to the bulk internal energy, not to the electrons. ``mode`` chooses the
time integration:

- ``explicit`` (default) adds :math:`\eta\vec{J}` to the edge EMFs in each
  stage of the integrator. The time step is limited to
  :math:`\mathrm{cfl}/\sum_d 2\eta/\Delta x_d^2` in each cell, with the cell
  :math:`\eta` and the hydro ``cfl`` (the resistivity package's time step
  estimate), as well as by the fast speed. The Poynting flux is added to the
  hydro energy fluxes in the same stage.
- ``implicit`` takes an operator-split backward Euler step after each
  hydro step, with no resistive time step limit. It solves

  .. math::

       \left[\mathsf{I} + \Delta t\left(\nabla\!\times\eta\nabla\!\times
         - \nabla\eta\nabla\!\cdot\right)\right]\vec{B}^* = \vec{B}^n

  for the face field :math:`\vec{B}^*` (``ffbulk::resistive_bfield``), then sets the
  edge EMF to :math:`\eta\nabla\!\times\!\vec{B}^*` and updates
  :math:`\vec{B}^{n+1} = \vec{B}^n - \Delta t\,\nabla\!\times\!(\eta\nabla\!\times\!\vec{B}^*)`
  by constrained transport, and the total energy with the Poynting flux
  :math:`\eta\vec{J}^*\times\vec{B}^*`. The grad-div term vanishes for a divergence-free
  field and makes the operator :math:`\mathsf{I} - \eta\Delta t\nabla^2` for
  constant :math:`\eta`, which multigrid handles well (this regularized
  system, including a spatially varying :math:`\eta`, follows Graves et al.,
  *J. Comput. Phys.* **227**, 4797, 2008). Because the final update
  is constrained transport, :math:`\nabla\!\cdot\!\vec{B}` stays at round-off
  whatever the solver tolerance. The solver is BiCGSTAB preconditioned by
  geometric multigrid, so ``parthenon/mesh/multigrid = true`` is required. Its
  options (``max_iterations``, ``residual_tolerance``, the multigrid
  smoother, ...) go in the ``<resistivity/solver_params>`` block. With
  mesh refinement, ``parthenon/mesh/base_block_coarsenings = 1`` lets
  multigrid coarsen below the root grid and reduces the iteration count.

Both modes work in cylindrical coordinates, where the faces on the axis have
zero area and are left unchanged. The solve uses the mesh boundary conditions
of ``ffbulk::bfield``. A zero-gradient copy of :math:`B_\phi` at a radial
boundary would leave the current :math:`J_z = B_\phi/r` on the boundary
edges, which drives a Poynting flux into the domain and makes round-off
:math:`B_\phi` grow when :math:`\eta` is large there. The resistivity package
therefore holds :math:`rB_\phi` constant in the ghosts of a cylindrical
``outflow`` boundary in :math:`r` (current-free outflow).

Resistivity Models
~~~~~~~~~~~~~~~~~~

``model`` sets :math:`\eta` in each cell from the state,
before each use (every stage in explicit mode, once per step in implicit
mode). All models are clamped to [``eta_min``, ``eta_max``];
``eta_max`` plays the role of a vacuum resistivity.

- ``constant`` (default): :math:`\eta` = ``eta``.
- ``power_law``: :math:`\eta = \eta_0\,(\rho/\rho_0)^{-\alpha}`, with
  :math:`\eta_0` = ``eta``, :math:`\rho_0` = ``rho0`` and
  :math:`\alpha` = ``exponent`` (both required), from the bulk
  density.
- ``spitzer``: ``eta`` times the Spitzer resistivity perpendicular to
  :math:`\vec{B}`, as a magnetic diffusivity in cgs units (cm\ :sup:`2`/s),

  .. math::

       \frac{1}{\eta_m} = \frac{4\pi}{c^2}\,\frac{n_e e^2\tau_e}{m_e}
         = \frac{4\pi}{c^2}\,\frac{3\,(k T_e)^{3/2}}{4\sqrt{2\pi m_e}\,Z e^2\ln\Lambda},

  which is :math:`\eta = 1.03\times10^{-2}\,Z\ln\Lambda\,T_\mathrm{eV}^{-3/2}`
  Ω cm (NRL formulary) times :math:`c^2/4\pi`. It needs
  ``physics/ionization = true``, which supplies :math:`T_e` and the charge
  state :math:`Z` of each material, and uses the ionization package's
  ``coulomb_logarithm`` choice, ``zbar_floor`` and
  ``ion_number_density_floor`` (Chapter :ref:`chap:ionization`). Materials in
  a mixed cell add as parallel conductors,
  :math:`1/\eta = \sum_m f_m/\eta_m` with :math:`f_m` the volume fractions,
  and ``eta`` multiplies the result. Cold or empty regions have
  :math:`\eta\to\infty`, so set a finite ``eta_max``: with the default
  the explicit time step underflows to zero there.

The curl-curl term needs :math:`\eta` on the edges, where the current lives.
The edge value is the control-volume weighted harmonic mean of the (up to
four) cells around the edge, :math:`\eta_e = V_e / \sum_c (V_{c,e}/\eta_c)`.
A current along the edge crosses these cells in parallel, so their
conductances add, a low-:math:`\eta` conductor is not swamped by a
neighbouring vacuum cell, and a piecewise linear steady state across a layer
interface on an edge is exact. The grad-div term uses the mean of the two
cells on each face. In the implicit step both are coefficients of the solve
and are restricted to the multigrid levels. Strong contrasts raise the solver
iteration count only mildly: across two layers with a :math:`\eta` contrast of
:math:`10^6` and :math:`\eta\Delta t\,\lambda_\mathrm{max}\sim5\times10^7`,
BiCGSTAB takes about 10 iterations to a tolerance of :math:`10^{-12}`.

Initial Conditions
------------------

The field is set from one of two optional methods of the Python class
named in the ``<regions>`` block (Chapter :ref:`chap:python`). Both fill
an :math:`(N,3)` output array in place:

- ``f_b_vector_potential(self, pos, a)`` returns the vector potential
  :math:`\vec{A}` at the cell edge centers. ``ffbulk::bfield`` is set to its
  discrete curl, so the initial :math:`\nabla\!\cdot\!\vec{B}` is zero to
  round-off. This is the preferred method.
- ``f_b_bfield(self, pos, b)`` returns :math:`\vec{B}` at the face
  centers; each face keeps its normal component. Initialization stops
  with an error unless the resulting discrete
  :math:`\nabla\!\cdot\!\vec{B}` vanishes to round-off. This suits fields
  that are uniform, or vary only along the face directions.

Without either method :math:`\vec{B} = 0`. Positions and vector
components follow the same Cartesian convention as the other state
setters: in cylindrical coordinates ``self.x``, ``self.y`` and
``self.z`` index the :math:`r`, :math:`\phi` and :math:`z` components.
The magnetic energy of the initial field is added to the total energy
automatically.

Diagnostics
-----------

The history file gains the total magnetic energy ``ME`` and the maximum
of :math:`|\nabla\!\cdot\!\vec{B}|\,\Delta x` (``max_divB_dx``, with
:math:`\Delta x` the smallest width of each cell), which should stay at
round-off. With implicit resistivity it also records
``resistivity_iterations``, the BiCGSTAB iterations of the latest
resistive solve. The cell-centered field ``ccbulk::bfield`` and the divergence
``ccbulk::divb`` can be added to the HDF5 outputs.

Example Decks
-------------

``inputs/mhd/`` holds the Brio–Wu shock tube (``brio_wu.py``), the
Orszag–Tang vortex (``orszag_tang.py``), field loop advection in 2D and
3D (``field_loop.py``, ``--3d`` for the loop inclined to the grid of
Gardiner & Stone 2008), and two cylindrical problems: field loop
advection in :math:`r`–:math:`z` (``field_loop_rz.py``) and a rotating
magnetized pinch equilibrium (``rotating_pinch.py``). The resistive
decay of a force-free field (``resistive_decay.py``) and of toroidal or
poloidal modes in :math:`r`–:math:`z` (``resistive_rz.py``) take
``--eta`` and ``--implicit``. For a spatially varying :math:`\eta`,
``resistive_layers.py`` decays the slowest discrete mode of two periodic
layers whose power law resistivities differ by ``--contrast``, and
``resistive_rz.py --soak`` soaks an axial field into a conducting core
:math:`r < 1/2` from a near vacuum, compared with a Bessel series.
``resistive_heating.py`` diffuses :math:`B_y = B_0 + b_1\sin 2\pi x` with
:math:`B_0 \gg b_1`, so the internal energy gained in each cell is the Ohmic
:math:`\eta J^2` only with the Poynting flux.
``rad_transport_mhd.py`` drives an SN Marshak wave into a fixed medium
threaded by a uniform field ``--b0``, and its temperature matches the run
without a field. Each deck takes ``--help``.

Input Parameters
----------------

.. list-table:: MHD parameters in the ``<physics>`` block.
   :class: wraptable
   :header-rows: 1
   :widths: 25 12 18 45

   * - Parameter
     - Type
     - Default
     - Description
   * - mhd
     - bool
     - ``false``
     - Evolve the ideal MHD equations with constrained transport.
   * - resistivity
     - bool
     - ``false``
     - Enable the resistivity package (requires ``mhd``).

.. list-table:: Parameters of the ``<resistivity>`` block (with ``physics/resistivity = true``).
   :class: wraptable
   :header-rows: 1
   :widths: 25 12 18 45

   * - Parameter
     - Type
     - Default
     - Description
   * - eta
     - Real
     - —
     - Magnetic diffusivity :math:`\eta` (Ohmic resistivity), in length\ :sup:`2`/time;
       :math:`\eta_0` of the power law, and a multiplier of the Spitzer resistivity (required).
   * - model
     - string
     - ``constant``
     - ``constant``, ``power_law`` or ``spitzer`` (needs ionization).
   * - rho0
     - Real
     - —
     - Reference density :math:`\rho_0` of ``power_law`` (required).
   * - exponent
     - Real
     - —
     - Exponent :math:`\alpha` of ``power_law``, :math:`\eta\propto\rho^{-\alpha}` (required).
   * - eta_min
     - Real
     - ``0``
     - Lower bound of :math:`\eta`.
   * - eta_max
     - Real
     - largest Real
     - Upper bound of :math:`\eta`, e.g. its vacuum value.
   * - mode
     - string
     - ``explicit``
     - ``explicit`` resistive EMF, or an operator-split ``implicit`` backward
       Euler step, which needs ``parthenon/mesh/multigrid = true``.

The reconstruction (``recon``, ``plm_slope_limit``) and ``cfl`` of the
``<hydro>`` block apply to MHD as well (Chapter :ref:`chap:hydro`).

Registered Fields
-----------------

With MHD enabled the hydro package registers the fields below in
addition to those of Chapter :ref:`chap:hydro`. ``ffbulk`` is
``face_variables::face_averaged::bulk``, ``eebulk`` is
``edge_variables::edge_averaged::bulk`` and ``ccbulk`` is
``cell_variables::cell_averaged::bulk``.

.. list-table:: Fields registered by the hydro package for MHD.
   :class: wraptable
   :header-rows: 1
   :widths: 30 14 16 40
   :name: tab:mhd-fields

   * - Field
     - Symbol
     - Components
     - Metadata / description
   * - ffbulk::bfield
     - :math:`\vec{B}\!\cdot\!\hat{n}`
     - —
     - Face, Independent, WithFluxes, FillGhost, Vector; face-normal magnetic field. The edge fluxes hold the EMFs.
   * - ccbulk::bfield
     - :math:`\vec{B}`
     - 3
     - Cell, Intensive, Vector, Derived, OneCopy; cell-centered magnetic field.
   * - ccbulk::divb
     - :math:`\nabla\!\cdot\!\vec{B}`
     - 1
     - Cell, Derived, OneCopy; discrete divergence of the field (diagnostic, filled before outputs).
   * - ffbulk::bnormal, ffbulk::vrho, ffbulk::emf
     - —
     - 1, 1, 2
     - Face, Derived, OneCopy, CellMemAligned; Riemann-solve scratch: a cell-aligned copy of the face-normal field, the upwind mass flux proxy and the two transverse face EMFs.

.. list-table:: Fields registered by the resistivity package.
   :class: wraptable
   :header-rows: 1
   :widths: 30 14 16 40

   * - Field
     - Symbol
     - Components
     - Metadata / description
   * - ffbulk::resistive_bfield
     - :math:`\vec{B}^*\!\cdot\!\hat{n}`
     - —
     - Face, Derived, WithFluxes, FillGhost, Vector, GMGRestrict, GMGProlongate, OperatorSplit; unknown of the implicit resistive solve (implicit resistivity only). The edge fluxes hold :math:`\eta\nabla\!\times\!\vec{B}^*`.
   * - ccbulk::eta
     - :math:`\eta`
     - 1
     - Cell, Derived, OneCopy; magnetic diffusivity from ``resistivity/model``.
   * - eebulk::eta
     - :math:`\eta_e`
     - —
     - Edge, Derived, OneCopy; harmonic mean of the cells around each edge, the curl-curl coefficient. Also GMGRestrict and OperatorSplit with implicit resistivity.
   * - ffbulk::eta
     - :math:`\eta_f`
     - —
     - Face, Derived, OneCopy; mean of the two cells on each face, the grad-div coefficient. Also GMGRestrict and OperatorSplit with implicit resistivity.
