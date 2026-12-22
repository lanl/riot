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
\tfrac{1}{2}\rho|\vec{v}|^2 + \tfrac{1}{2}B^2`. The factors of :math:`c`
are absorbed into the electric field and the current: the EMF
:math:`\vec{\mathcal{E}} = c\vec{E}_\mathrm{HL}` and, with the resistivity
package, :math:`\vec{J} = \nabla\!\times\!\vec{B} = \vec{J}_\mathrm{HL}/c`,
where :math:`\vec{E}_\mathrm{HL}` and :math:`\vec{J}_\mathrm{HL}` are the
Heaviside–Lorentz fields (so :math:`\nabla\!\times\!\vec{B} =
\vec{J}_\mathrm{HL}/c` without displacement current). The bulk internal energy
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
hydro; the conduction of the ionization package stays isotropic (it does not
follow :math:`\vec{B}`), while the ``braginskii`` electron conductivity of the
generalized Ohm's law package follows it (see :ref:`sec:gol-conduction`). Sparse physics is turned off
automatically when MHD is enabled.

Generalized Ohm's law
---------------------

``physics/generalized_ohm = true`` enables the generalized Ohm's law package.
It has two parts, either of which may be turned off: Ohmic resistivity
(``resistivity``, on by default, which needs ``physics/mhd = true``) and a
nonlinear electron conduction step (``electron_conduction``, off by default,
which needs ``physics/ionization = true``; see :ref:`sec:gol-conduction`), so
the conduction step can also run on a hydro problem without a field.

Resistivity works through the magnetic diffusivity :math:`D_\eta > 0`
(length\ :sup:`2`/time), built from the Gaussian resistivity :math:`\eta` (s)
as :math:`D_\eta = c^2\eta/4\pi`, so that the factors of :math:`c` are absorbed
and all of the parameters and fields below hold :math:`D_\eta`,

.. math::

     \frac{\partial \vec{B}}{\partial t} + \nabla\!\times\!\left(\vec{\mathcal{E}}
       + D_\eta\vec{J}\right) = \vec{0}, \qquad \vec{J} = \nabla\!\times\!\vec{B}.

The current lives on the cell edges, so the resistive EMF goes through the same
constrained transport update and flux correction as the ideal EMF and
:math:`\nabla\!\cdot\!\vec{B}` stays at round-off. The total energy flux gains
the Poynting flux :math:`D_\eta\vec{J}\times\vec{B}`, so the total energy is
conserved and the magnetic energy lost is deposited as the Ohmic heating
:math:`D_\eta J^2`: in the electrons with ``physics/ionization = true``,
otherwise in the bulk internal energy. ``mode`` chooses the time integration:

- ``explicit`` (default) adds :math:`D_\eta\vec{J}` to the edge EMFs in each
  stage of the integrator. The time step is limited to
  :math:`\mathrm{cfl}/\sum_d 2D_\eta/\Delta x_d^2`, with the hydro ``cfl``.
- ``implicit`` takes an operator-split backward Euler step after each hydro
  step, with no resistive time step limit, solving

  .. math::

       \left[\mathsf{I} + \Delta t\left(\nabla\!\times D_\eta\nabla\!\times
         - \nabla D_\eta\nabla\!\cdot\right)\right]\vec{B}^* = \vec{B}^n

  for the face field :math:`\vec{B}^*` (``ffbulk::resistive_bfield``) and
  updating :math:`\vec{B}` by constrained transport with the EMF
  :math:`D_\eta\nabla\!\times\!\vec{B}^*`, so :math:`\nabla\!\cdot\!\vec{B}`
  stays at round-off whatever the solver tolerance. The grad-div term, which
  vanishes for a divergence-free field, regularizes the operator (Graves et
  al., *J. Comput. Phys.* **227**, 4797, 2008). The solver is BiCGSTAB
  preconditioned by geometric multigrid, so ``parthenon/mesh/multigrid =
  true`` is required; its options go in the ``<generalized_ohm/solver_params>``
  block. With mesh refinement, ``parthenon/mesh/base_block_coarsenings = 1``
  reduces the iteration count.

Both modes work in cylindrical coordinates, where the faces on the axis are
left unchanged. The solve uses the boundary conditions of ``ffbulk::bfield``,
except that a cylindrical ``outflow`` boundary in :math:`r` holds
:math:`rB_\phi` constant in the ghosts (current-free outflow).

Resistivity Models
~~~~~~~~~~~~~~~~~~

``model`` sets :math:`D_\eta` in each cell from the state, clamped to
[``eta_min``, ``eta_max``]; ``eta_max`` plays the role of a vacuum diffusivity.
On the edges :math:`D_\eta` is the volume weighted harmonic mean of the cells
around the edge, and on the faces the mean of the two cells.

- ``constant`` (default): :math:`D_\eta` = ``eta``.
- ``power_law``: :math:`D_\eta = D_{\eta,0}\,(\rho/\rho_0)^{-\alpha}`, with
  :math:`D_{\eta,0}` = ``eta``, :math:`\rho_0` = ``rho0`` and
  :math:`\alpha` = ``exponent`` (both required), from the bulk density.
- ``spitzer``: ``eta`` times the Spitzer magnetic diffusivity in cgs units,
  for each material :math:`m`

  .. math::

       \frac{1}{D_{\eta,m}} = \frac{4\pi}{c^2}\,\frac{n_e e^2\tau_e}{m_e}
         = \frac{4\pi}{c^2}\,\frac{3\,(k T_e)^{3/2}}{4\sqrt{2\pi m_e}\,Z e^2\ln\Lambda},

  added over the materials of a mixed cell as parallel conductors,
  :math:`1/D_\eta = \sum_m f_m/D_{\eta,m}` with :math:`f_m` the volume
  fractions. It needs ``physics/ionization = true``, and uses its
  ``coulomb_logarithm``, ``zbar_floor`` and ``ion_number_density_floor``
  (Chapter :ref:`chap:ionization`). Cold or empty regions have
  :math:`D_\eta\to\infty`, so set a finite ``eta_max``.
- ``braginskii``: the tensor diffusivity of a magnetized plasma,

  .. math::

       \vec{\mathcal{E}}_\eta = D_\parallel\vec{J}
         + (D_\perp - D_\parallel)(\mathsf{I} - \hat{b}\hat{b})\cdot\vec{J},

  with :math:`\hat{b} = \vec{B}/|\vec{B}|` and each diffusivity ``eta``
  times the ``spitzer`` one scaled by the resistivities
  :math:`\alpha_\parallel(Z)` and :math:`\alpha_\perp(Z, x_e)` of Davies et
  al., *Phys. Plasmas* **28**, 012305 (2021), at the Hall parameter
  :math:`x_e = \omega_{ce}\tau_e`. The cross-field (wedge) term is left out.
  The correction :math:`\mathsf{W} = (D_\perp - D_\parallel)(\mathsf{I} -
  \hat{b}\hat{b})` acts on the cell current, so it only removes energy and
  :math:`\nabla\!\cdot\!\vec{B}` stays at round-off. In the implicit step it is
  part of the operator on every multigrid level whose blocks are wider than one
  cell. The explicit time step uses :math:`D_\perp`. It needs
  ``physics/ionization = true`` and ``parthenon/mesh/nghost`` of at least 2.

.. _`sec:gol-conduction`:

Electron Conduction
~~~~~~~~~~~~~~~~~~~

``electron_conduction = true`` adds an operator-split backward Euler step for
the electron temperature after the resistive step,

.. math::

     E_e(T_e^{n+1}) - E_e^n = \Delta t\,\nabla\!\cdot\!\left(\kappa(T_e^{n+1})\nabla T_e^{n+1}\right),

with :math:`E_e` and :math:`T_e` of the ionization package (Chapter
:ref:`chap:ionization`). It replaces ``ionization/electron_thermal_conduction``,
the step linearized at :math:`T^n`; enabling both is an error. Ion conduction
stays in the ionization package. The equation is solved fully nonlinearly by up
to ``electron_conduction_iterations`` iterations of

.. math::

     \left[\rho c_v(T^k) - \Delta t\,\nabla\!\cdot\!\kappa(T^k)\nabla\right]\delta
       = E_e^n - E_e(T^k) + \Delta t\,\nabla\!\cdot\!\left(\kappa(T^k)\nabla T^k\right),
     \qquad T^{k+1} = T^k + \delta,

with, if ``electron_conduction_newton`` (default ``true``), the derivative
:math:`\partial\kappa/\partial T_e = s\,\kappa/T_e` of the face conductivity
added to the Jacobian (:math:`s` the exponent of the model in :math:`T_e`;
the multigrid preconditioner keeps the lagged-coefficient operator), and
otherwise the lagged-coefficient (Picard) Jacobian. An update that would lower
:math:`T_e` by more than 90% is applied as :math:`T_e\,e^{\delta/T_e}`. The
iterations stop when :math:`\sum|\delta|/\sum T_e` falls below
``electron_conduction_tolerance`` or the RMS over the cells of the residual of
the iterate relative to :math:`\rho c_{ve} T_e` falls below
``electron_conduction_residual_tolerance`` (default ``0``, off), otherwise the
step continues with a warning. The energies are updated by the divergence of
the heat flux at the final iterate, so the step conserves energy to round-off
whether or not it converged. The solver is BiCGSTAB preconditioned by geometric multigrid
(``parthenon/mesh/multigrid = true`` is required), with its options in the
``<generalized_ohm/conduction_solver_params>`` block.

``electron_conductivity_model`` sets :math:`\kappa` in each cell, and the face
conductivity is the mean of the two cells:

- ``spitzer`` (default): ``electron_conductivity`` times the Spitzer–Härm
  conductivity of the ionization package (:math:`s = 5/2`), the materials of a
  mixed cell added with their volume fractions.
- ``constant``: :math:`\kappa` = ``electron_conductivity`` (:math:`s = 0`).
- ``power_law``: :math:`\kappa = \kappa_0\,(T_e/T_0)^n`, with :math:`\kappa_0`
  = ``electron_conductivity``, :math:`T_0` =
  ``electron_conductivity_temperature`` and :math:`n` =
  ``electron_conductivity_exponent`` (:math:`s = n`).
- ``braginskii``: :math:`\kappa = \kappa_\perp\mathsf{I} + (\kappa_\parallel -
  \kappa_\perp)\hat{b}\hat{b}`, with :math:`\kappa_\parallel` the ``spitzer``
  conductivity and :math:`\kappa_\perp/\kappa_\parallel` Braginskii's ratio
  (Rev. Plasma Phys. 1, 205, 1965, Table 2, interpolated in :math:`1/Z`) at
  the Hall parameter of each material. The anisotropic correction is
  symmetric and positive semi-definite, is in the operator on every
  multigrid level whose blocks are wider than one cell, and is lagged in the
  Newton Jacobian. It needs ``physics/mhd = true`` and
  ``parthenon/mesh/nghost`` of at least 2. The multigrid iterations still grow
  with resolution at strong anisotropy, so it is meant for :math:`x_e \lesssim
  1` and :math:`\kappa_\parallel/\kappa_\perp \lesssim 10`.

``electron_flux_limiter`` :math:`f > 0` limits the heat flux smoothly: every
electron coefficient (:math:`\kappa_\parallel`, :math:`\kappa_\perp`,
:math:`\kappa_\wedge` and :math:`\beta`, in both the field and electron steps)
is multiplied by :math:`\phi = 1/(1 + |q|/(f q_{fs}))`, with :math:`|q|` the
Spitzer–Härm flux of :math:`T_e^n` and :math:`q_{fs} = n_e k_B T_e \sqrt{k_B
T_e/m_e}` (``gol::heat_flux_ratio`` holds :math:`|q|/(f q_{fs})`), fixed for
the step. The flux is bounded by about :math:`f q_{fs}`. It needs
``electron_conduction``.

The time step limits the change of :math:`T_e` across the step to about
``fractional_change_scale`` of :math:`\max(T_e, T_\mathrm{floor})`, with
:math:`T_\mathrm{floor}` = ``T_scale_floor``.

Thermoelectric Coupling
~~~~~~~~~~~~~~~~~~~~~~~

``thermoelectric = true`` adds the thermal force to Ohm's law and the matching
Peltier heat flux to the electron conduction, with :math:`\beta =
\beta_\perp\mathsf{I} + (\beta_\parallel - \beta_\perp)\hat{b}\hat{b}` of
Braginskii's Table 2 at the Hall parameter of each material, mixed by volume.
With :math:`\chi = c/(\sqrt{4\pi}e)`,

.. math::

     \vec{\mathcal{E}}_s = -\chi k_B\,\beta\cdot\nabla T_e, \qquad
     \vec{q}_\Pi = -\chi k_B\,T_e\,\beta\cdot\vec{J}.

:math:`\beta` is set at the start of the resistive step from :math:`\vec{B}^n`
and :math:`T_e^n`. The Seebeck EMF of :math:`T_e^n` enters the right-hand side
of the field solve and the final EMF and Poynting flux, and the conduction step
adds the Peltier flux of :math:`\vec{J}^{n+1}`, explicit in each iterate.
Both energies are updated by flux divergences, so the total energy is conserved
to round-off and the discrete Seebeck work and Peltier heating cancel in space;
the split in time leaves a remainder of first order in :math:`\Delta t`. The
cross-field part is the ``nernst`` and ``ettingshausen`` options. It needs the
``braginskii`` resistivity with ``mode = implicit`` and ``electron_conduction =
true``.

Biermann Battery
~~~~~~~~~~~~~~~~

``biermann = true`` adds the EMF

.. math::

     \vec{\mathcal{E}}_B = -\chi k_B\,T_e\nabla\ln n_e,

the electron pressure gradient force less the gradient part, which generates
no field. It is a source independent of :math:`\vec{B}`, from :math:`T_e` and
:math:`n_e` of the start of the step (:math:`n_e` floored at the product of the
ionization ``zbar_floor`` and ``ion_number_density_floor``), built on the edges
from node values so that no field is generated, to round-off, where
:math:`T_e` or :math:`n_e` is uniform or :math:`T_e` is affine in :math:`\ln
n_e`. It enters the field solve and the energy like the Seebeck EMF. It needs
``mode = implicit`` and ionization, with any resistivity model. Unresolved
shocks generate field that does not converge with resolution (Graziani et al.
2015), and no shock switch is applied.

Nernst Effect
~~~~~~~~~~~~~

``nernst = true`` adds the cross-field thermoelectric EMF,

.. math::

     \vec{\mathcal{E}}_N = -\chi k_B\,\beta_\wedge\,\hat{b}\times\nabla T_e
     = -\vec{u}_N\times\vec{B}, \qquad
     \vec{u}_N = -\nu\,\nabla_\perp T_e, \qquad
     \nu = \frac{\beta_\wedge}{x_e}\frac{k_B\tau_e}{m_e},

which advects the field down the electron temperature gradient.
:math:`\nu` (``ccbulk::nernst_coefficient``) is finite at :math:`\vec{B} = 0`.
The EMF is the donor-cell EMF of :math:`\vec{u}_N` and :math:`\vec{B}^n`,
explicit, and enters the field solve and the energy like the Seebeck EMF. The
time step is limited to :math:`C / \max\sum_d |u_{N,d}|/\Delta x_d`, with the
hydro ``cfl`` :math:`C`. It needs the ``braginskii`` resistivity with ``mode =
implicit``.

Ettingshausen Effect
~~~~~~~~~~~~~~~~~~~~

``ettingshausen = true`` adds the cross-field part of the Peltier heat flux,

.. math::

     \vec{q}_E = -\chi k_B\,T_e\,\beta_\wedge\,\hat{b}\times\vec{J}
     = -\nu\,T_e\,\vec{B}\times\vec{J},

with the :math:`\nu` of the Nernst effect, of the field and current of
:math:`\vec{B}^{n+1}`, explicit in each iterate like the rest of the Peltier
flux. With the Nernst EMF it exchanges energy reversibly between the field and
the electrons. It has no time step limit of its own. It needs
``thermoelectric = true``.

Righi–Leduc Effect
~~~~~~~~~~~~~~~~~~

``righi_leduc = true`` adds the cross-field part of the electron heat flux,

.. math::

     \vec{q}_{RL} = -\kappa_\wedge\,\hat{b}\times\nabla T_e
     = \nabla\times(T_e\vec{w}) + T_e\vec{u}, \qquad
     \vec{w} = \kappa_\wedge\hat{b}, \qquad \vec{u} = -\nabla\times\vec{w},

with :math:`\kappa_\wedge` from Braginskii's table, zero at :math:`\vec{B} =
0`. Only the advective part :math:`T_e\vec{u}` is kept, with :math:`\vec{u}`
(``gol::righi_leduc_velocity``) the discrete curl of :math:`\vec{w}`
(``gol::righi_leduc``) of :math:`\vec{B}^{n+1}` and :math:`T_e^n`, divergence
free on every level, so a uniform :math:`T_e` stays uniform with mesh
refinement too. The flux is the upwind :math:`T_e^n`, explicit and first order.
The time step is limited to :math:`C\min 2V\rho c_{v,e}/\sum_f |u_f| A_f`, with
the hydro ``cfl`` :math:`C`. Dropping :math:`\nabla\times(T_e\vec{w})` changes
the flux through the boundary of a non-periodic domain. It needs
``electron_conductivity_model = braginskii``.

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
resistive solve. With electron conduction it records
``electron_conduction_iterations``, the nonlinear iterations of the latest
step, and ``electron_conduction_solver_iterations``, the most linear solver
iterations of one of them. The cell-centered field ``ccbulk::bfield`` and the divergence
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
``--eta`` and ``--implicit``. For a spatially varying :math:`D_\eta`,
``resistive_layers.py`` decays the slowest discrete mode of two periodic
layers whose power law diffusivities differ by ``--contrast``, and
``resistive_rz.py --soak`` soaks an axial field into a conducting core
:math:`r < 1/2` from a near vacuum, compared with a Bessel series.
``resistive_heating.py`` diffuses :math:`B_y = B_0 + b_1\sin 2\pi x` with
:math:`B_0 \gg b_1`, so the internal energy gained in each cell is the Ohmic
:math:`D_\eta J^2` only with the Poynting flux.
``rad_transport_mhd.py`` drives an SN Marshak wave into a fixed medium
threaded by a uniform field ``--b0``, and its temperature matches the run
without a field. ``resistive_aniso.py`` decays a Fourier mode across or along a
strong uniform field in hydrogen with the ``braginskii`` model, and ``--noise``
adds a broad spectrum of modes. ``conduction_aniso.py`` decays an electron
temperature mode with the ``braginskii`` conductivity in a uniform field along
``--bdir``, across or along the wave vector, also with ``--noise``.
``heat_wave.py`` runs the Zel'dovich heat wave of :math:`\kappa \propto
T^{5/2}` (``power_law``) against its self-similar solution, with
``--iterations 1`` for the linearized step and ``--newton``.
``thermoelectric.py`` generates a field from the Seebeck EMF of an electron
temperature mode across a uniform field (``--case seebeck``), or balances the
Seebeck work against the Peltier heating at a current (``--case peltier``).
``biermann.py`` generates a field from crossed electron temperature and density
gradients (``--case cross``), or none with the temperature affine in the
logarithm of the density, or uniform.
``nernst.py`` advects a field down an electron temperature mode by the Nernst
effect: a uniform field across the gradient (``--case compress``), a field
with a mode of its own (``--case advect``) or in the plane (``--case
oblique``), or a field on the cold half only (``--case half``). ``--length``
and ``--free_dt`` shrink the domain until the Nernst limit sets the step.
``ettingshausen.py`` heats the electrons where a field mode is weakest by the
Ettingshausen flux, at uniform temperature. ``righi_leduc.py`` carries heat
along an electron temperature mode across a field mode by the Righi–Leduc flux
(``--no_righi_leduc`` for a control run). Each deck takes ``--help``.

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
   * - generalized_ohm
     - bool
     - ``false``
     - Enable the generalized Ohm's law package (requires hydro).

.. list-table:: Parameters of the ``<generalized_ohm>`` block (with ``physics/generalized_ohm = true``).
   :class: wraptable
   :header-rows: 1
   :widths: 25 12 18 45

   * - Parameter
     - Type
     - Default
     - Description
   * - resistivity
     - bool
     - ``true``
     - Ohmic resistivity (requires ``physics/mhd``); the parameters from ``eta`` to
       ``mode`` apply only with it.
   * - eta
     - Real
     - —
     - Magnetic diffusivity :math:`D_\eta` (not the resistivity :math:`\eta`), in
       length\ :sup:`2`/time; :math:`D_{\eta,0}` of the power law, and a multiplier of the
       ``spitzer`` and ``braginskii`` diffusivities (required).
   * - model
     - string
     - ``constant``
     - ``constant``, ``power_law``, ``spitzer`` or ``braginskii`` (both need
       ionization).
   * - rho0
     - Real
     - —
     - Reference density :math:`\rho_0` of ``power_law`` (required).
   * - exponent
     - Real
     - —
     - Exponent :math:`\alpha` of ``power_law``, :math:`D_\eta\propto\rho^{-\alpha}` (required).
   * - eta_min
     - Real
     - ``0``
     - Lower bound of :math:`D_\eta`.
   * - eta_max
     - Real
     - largest Real
     - Upper bound of :math:`D_\eta`, e.g. its vacuum value.
   * - mode
     - string
     - ``explicit``
     - ``explicit`` resistive EMF, or an operator-split ``implicit`` backward
       Euler step, which needs ``parthenon/mesh/multigrid = true``.
   * - electron_conduction
     - bool
     - ``false``
     - Nonlinear electron conduction step (requires ``physics/ionization`` and
       ``parthenon/mesh/multigrid``; excludes ``ionization/electron_thermal_conduction``).
   * - electron_conductivity_model
     - string
     - ``spitzer``
     - ``constant``, ``power_law``, ``spitzer`` or ``braginskii`` (requires ``physics/mhd`` and ``nghost`` :math:`\ge` 2).
   * - electron_conductivity
     - Real
     - ``1``
     - :math:`\kappa_0`: the constant, the power-law coefficient or the multiplier of ``spitzer``.
   * - electron_conductivity_temperature
     - Real
     - ``1``
     - :math:`T_0` of ``power_law``.
   * - electron_conductivity_exponent
     - Real
     - ``2.5``
     - :math:`n` of ``power_law``.
   * - electron_conduction_iterations
     - int
     - ``20``
     - Maximum nonlinear iterations; 1 for the linearized step.
   * - electron_conduction_tolerance
     - Real
     - ``1e-8``
     - Tolerance on :math:`\sum|\delta T_e|/\sum T_e` of the iterations.
   * - electron_conduction_residual_tolerance
     - Real
     - ``0``
     - Tolerance on the RMS relative residual of the iterations; 0 for none.
   * - electron_conduction_newton
     - bool
     - ``true``
     - Add the :math:`\partial\kappa/\partial T_e` terms to the Jacobian (Newton).
   * - electron_flux_limiter
     - Real
     - ``0``
     - Heat flux limiter :math:`f`, bounding the flux by about :math:`f n_e k_B T_e v_{te}` with a cell factor of :math:`T_e^n` on :math:`\kappa` and :math:`\beta`; 0 for none.
   * - thermoelectric
     - bool
     - ``false``
     - Seebeck EMF and Peltier heat flux (requires ``model = braginskii``, ``mode = implicit`` and ``electron_conduction``).
   * - biermann
     - bool
     - ``false``
     - Biermann battery EMF :math:`-\chi k_B T_e\nabla\ln n_e` (requires ``mode = implicit`` and ionization).
   * - nernst
     - bool
     - ``false``
     - Nernst EMF :math:`-\vec{u}_N\times\vec{B}`, with its time step limit (requires ``model = braginskii`` and ``mode = implicit``).
   * - ettingshausen
     - bool
     - ``false``
     - Ettingshausen heat flux :math:`-\nu T_e\vec{B}\times\vec{J}` (requires ``thermoelectric``).
   * - righi_leduc
     - bool
     - ``false``
     - Righi–Leduc heat flux :math:`-\kappa_\wedge\hat{b}\times\nabla T_e`, with its time step limit (requires ``electron_conductivity_model = braginskii``).
   * - fractional_change_scale
     - Real
     - ``0.1``
     - Allowed fractional change of :math:`T_e` in the step of the generalized Ohm's law (time step limit).
   * - T_scale_floor
     - Real
     - ``1``
     - Temperature floor of the fractional change.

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

.. list-table:: Fields registered by the generalized Ohm's law package.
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
     - Face, Derived, WithFluxes, FillGhost, Vector, GMGRestrict, GMGProlongate, OperatorSplit; unknown of the implicit resistive solve (implicit resistivity only). The edge fluxes hold :math:`D_\eta\nabla\!\times\!\vec{B}^*`.
   * - ccbulk::Deta
     - :math:`D_\eta`
     - 1
     - Cell, Derived, OneCopy; magnetic diffusivity from ``generalized_ohm/model``.
   * - eebulk::Deta
     - :math:`D_{\eta,e}`
     - —
     - Edge, Derived, OneCopy; harmonic mean of the cells around each edge, the curl-curl coefficient. Also GMGRestrict and OperatorSplit with implicit resistivity.
   * - ffbulk::Deta
     - :math:`D_{\eta,f}`
     - —
     - Face, Derived, OneCopy; mean of the two cells on each face, the grad-div coefficient. Also GMGRestrict and OperatorSplit with implicit resistivity.
   * - ccbulk::Deta_aniso
     - :math:`\mathsf{W}`
     - 6
     - Cell, Derived, OneCopy; anisotropic correction :math:`(D_\perp - D_\parallel)(\mathsf{I} - \hat{b}\hat{b})` of the ``braginskii`` model (not the full tensor), in Voigt order (xx, yy, zz, yz, zx, xy). Also OperatorSplit, GMGRestrict and FillGhost with implicit resistivity.
   * - ccbulk::resistive_cell_emf
     - :math:`\mathsf{W}\vec{J} + \vec{\mathcal{E}}_s`
     - 3
     - Cell, Derived, OneCopy; cell-centered EMF of the anisotropic correction of the ``braginskii`` model and, with ``thermoelectric``, the Seebeck EMF (scratch). Also OperatorSplit with implicit resistivity.
   * - ccbulk::thermoelectric_perp, ccbulk::thermoelectric_aniso
     - :math:`\chi k_B\beta_\perp`, :math:`\vec{s}`
     - 1, 3
     - Cell, Derived, OneCopy, OperatorSplit; thermoelectric coefficient :math:`\chi k_B\beta = \chi k_B\beta_\perp\mathsf{I} + \vec{s}\vec{s}^T`. ``thermoelectric`` only.
   * - ccbulk::nernst_coefficient, ccbulk::nernst_velocity
     - :math:`\nu`, :math:`\vec{u}_N`
     - 1, 3
     - Cell, Derived, OneCopy, OperatorSplit; Nernst coefficient and cell Nernst velocity. The coefficient with ``nernst`` or ``ettingshausen``, the velocity with ``nernst`` only.
   * - gol::D, gol::Dcell, gol::dDcell_dT
     - :math:`\Delta t\,\kappa`
     - —, 1, 1
     - Face and Cell, Derived, OneCopy, OperatorSplit; face and cell :math:`\Delta t\,\kappa` of the electron conduction step, and :math:`\partial(\Delta t\,\kappa)/\partial T_e` (``electron_conduction_newton`` only). The face values are also GMGRestrict.
   * - gol::delta, gol::diag_loc
     - :math:`\delta`, :math:`\rho c_v`
     - 1, 1
     - Cell, Derived, OperatorSplit, GMGRestrict; unknown and heat capacity of the electron conduction iterations (``delta`` also WithFluxes, FillGhost, GMGProlongate; ``diag_loc`` also OneCopy).
   * - gol::temperature_old, gol::temp_tstep_criterion
     - :math:`T_e^*`, :math:`T_e^n`
     - 1, 1
     - Cell, Derived, OneCopy; electron temperature after the field step, and :math:`T_e^n` until it becomes the time step criterion of the change of :math:`T_e`.
   * - gol::heat_flux_ratio
     - :math:`|q|/(f q_{fs})`
     - 1
     - Cell, Derived, OneCopy, FillGhost, OperatorSplit; ratio of the unlimited heat flux of :math:`T_e^n` to the limit, every electron coefficient divided by one plus it. ``electron_conduction`` or ``nernst``.
   * - gol::Daniso
     - :math:`\mathsf{W}`
     - 6
     - Cell, Derived, OneCopy, OperatorSplit, GMGRestrict, FillGhost; anisotropic correction :math:`\mathsf{W} = \Delta t\,(\kappa_\parallel - \kappa_\perp)\hat{b}\hat{b}` of the ``braginskii`` model (not the full tensor), in Voigt order (xx, yy, zz, yz, zx, xy). ``braginskii`` only.
   * - gol::peltier
     - :math:`\chi k_B\beta\cdot\vec{J}`
     - 3
     - Cell, Derived, OneCopy, Vector, OperatorSplit; cell Peltier vector of the current, the Peltier flux over :math:`T_e`. ``thermoelectric`` only.
   * - gol::righi_leduc
     - :math:`\kappa_\wedge\hat{b}`
     - 3
     - Cell, Derived, OneCopy, Vector, OperatorSplit; Righi–Leduc vector :math:`\vec{w}`, at unit time step after the time step estimate. ``righi_leduc`` only.
   * - gol::righi_leduc_velocity
     - :math:`\vec{u} = -\nabla\times\vec{w}`
     - —
     - Face, Derived, OneCopy, WithFluxes, OperatorSplit; Righi–Leduc velocity on the faces, its edge fluxes the edge :math:`\vec{w}`. ``righi_leduc`` only.
