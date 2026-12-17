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
It has two parts: Ohmic resistivity (``resistivity``, on by default, which
needs ``physics/mhd = true``) and a nonlinear electron conduction step
(``electron_conduction``, off by default, which needs ``physics/ionization =
true``; see :ref:`sec:gol-conduction` below). Either may be turned off, so the
conduction step can also run on a hydro problem without a field. Resistivity
works through the magnetic
diffusivity :math:`D_\eta > 0` (length\ :sup:`2`/time) set by ``eta`` of the
``<generalized_ohm>`` block. It is built from the Gaussian resistivity
:math:`\eta` (s) as :math:`D_\eta = c^2\eta/4\pi`. Ohm's law
:math:`\vec{E}_\mathrm{HL} = (\eta/4\pi)\vec{J}_\mathrm{HL}` becomes
:math:`\vec{\mathcal{E}} = D_\eta\vec{J}` with the factors of :math:`c` in
:math:`\vec{\mathcal{E}}` and :math:`\vec{J}` above, so the constant is absorbed,
and all of the parameters and fields below hold :math:`D_\eta`,

.. math::

     \frac{\partial \vec{B}}{\partial t} + \nabla\!\times\!\left(\vec{\mathcal{E}}
       + D_\eta\vec{J}\right) = \vec{0}, \qquad \vec{J} = \nabla\!\times\!\vec{B}.

The current :math:`\vec{J}` lives on the cell edges, as the circulation of the
face field around each edge divided by the area it encloses, so the resistive
EMF :math:`D_\eta\vec{J}` goes through the same constrained transport update
and flux correction as the ideal EMF, and :math:`\nabla\!\cdot\!\vec{B}` stays at
round-off. The total energy includes :math:`\tfrac{1}{2}B^2`, and its flux
gains the resistive Poynting flux :math:`D_\eta\vec{J}\times\vec{B}`, so the
total energy is conserved and the magnetic energy lost in each cell is
deposited there as the Ohmic heating :math:`D_\eta J^2`. On each face the
flux is built from the mean resistive EMF of the edges bounding the face and
the mean cell-centered field of the two cells, as in Athena++. With
``physics/ionization = true`` the heating goes to the electron internal
energy and the ion energy is unchanged; otherwise it goes to the bulk
internal energy. ``mode`` chooses the time integration:

- ``explicit`` (default) adds :math:`D_\eta\vec{J}` to the edge EMFs in each
  stage of the integrator. The time step is limited to
  :math:`\mathrm{cfl}/\sum_d 2D_\eta/\Delta x_d^2` in each cell, with the cell
  :math:`D_\eta` and the hydro ``cfl`` (the package's time step
  estimate), as well as by the fast speed. The Poynting flux is added to the
  hydro energy fluxes in the same stage.
- ``implicit`` takes an operator-split backward Euler step after each
  hydro step, with no resistive time step limit. It solves

  .. math::

       \left[\mathsf{I} + \Delta t\left(\nabla\!\times D_\eta\nabla\!\times
         - \nabla D_\eta\nabla\!\cdot\right)\right]\vec{B}^* = \vec{B}^n

  for the face field :math:`\vec{B}^*` (``ffbulk::resistive_bfield``), then sets the
  edge EMF to :math:`D_\eta\nabla\!\times\!\vec{B}^*` and updates
  :math:`\vec{B}^{n+1} = \vec{B}^n - \Delta t\,\nabla\!\times\!(D_\eta\nabla\!\times\!\vec{B}^*)`
  by constrained transport, and the total energy with the Poynting flux
  :math:`D_\eta\vec{J}^*\times\vec{B}^*`. The grad-div term vanishes for a divergence-free
  field and makes the operator :math:`\mathsf{I} - D_\eta\Delta t\nabla^2` for
  constant :math:`D_\eta`, which multigrid handles well (this regularized
  system, including a spatially varying :math:`D_\eta`, follows Graves et al.,
  *J. Comput. Phys.* **227**, 4797, 2008). Because the final update
  is constrained transport, :math:`\nabla\!\cdot\!\vec{B}` stays at round-off
  whatever the solver tolerance. The solver is BiCGSTAB preconditioned by
  geometric multigrid, so ``parthenon/mesh/multigrid = true`` is required. Its
  options (``max_iterations``, ``residual_tolerance``, the multigrid
  smoother, ...) go in the ``<generalized_ohm/solver_params>`` block. With
  mesh refinement, ``parthenon/mesh/base_block_coarsenings = 1`` lets
  multigrid coarsen below the root grid and reduces the iteration count.

Both modes work in cylindrical coordinates, where the faces on the axis have
zero area and are left unchanged. The solve uses the mesh boundary conditions
of ``ffbulk::bfield``. A zero-gradient copy of :math:`B_\phi` at a radial
boundary would leave the current :math:`J_z = B_\phi/r` on the boundary
edges, which drives a Poynting flux into the domain and makes round-off
:math:`B_\phi` grow when :math:`D_\eta` is large there. The package
therefore holds :math:`rB_\phi` constant in the ghosts of a cylindrical
``outflow`` boundary in :math:`r` (current-free outflow).

Resistivity Models
~~~~~~~~~~~~~~~~~~

``model`` sets :math:`D_\eta` in each cell from the state,
before each use (every stage in explicit mode, once per step in implicit
mode). All models are clamped to [``eta_min``, ``eta_max``];
``eta_max`` plays the role of a vacuum diffusivity.

- ``constant`` (default): :math:`D_\eta` = ``eta``.
- ``power_law``: :math:`D_\eta = D_{\eta,0}\,(\rho/\rho_0)^{-\alpha}`, with
  :math:`D_{\eta,0}` = ``eta``, :math:`\rho_0` = ``rho0`` and
  :math:`\alpha` = ``exponent`` (both required), from the bulk
  density.
- ``spitzer``: ``eta`` times the magnetic diffusivity of the Spitzer
  resistivity perpendicular to :math:`\vec{B}`, in cgs units (cm\ :sup:`2`/s),
  for each material :math:`m`,

  .. math::

       \frac{1}{D_{\eta,m}} = \frac{4\pi}{c^2}\,\frac{n_e e^2\tau_e}{m_e}
         = \frac{4\pi}{c^2}\,\frac{3\,(k T_e)^{3/2}}{4\sqrt{2\pi m_e}\,Z e^2\ln\Lambda},

  which is :math:`D_{\eta,m} = c^2\eta_m/4\pi` for the resistivity
  :math:`\eta_m = 1.03\times10^{-2}\,Z\ln\Lambda\,T_\mathrm{eV}^{-3/2}`
  Ω cm of the NRL formulary. Converting Ω cm to s (dividing by
  :math:`8.988\times10^{11}`) gives
  :math:`D_{\eta,m}\,[\mathrm{cm^2/s}] \approx 7.96\times10^{7}\,\eta_m\,[\Omega\,\mathrm{cm}]`. It needs
  ``physics/ionization = true``, which supplies :math:`T_e` and the charge
  state :math:`Z` of each material, and uses the ionization package's
  ``coulomb_logarithm`` choice, ``zbar_floor`` and
  ``ion_number_density_floor`` (Chapter :ref:`chap:ionization`). Materials in
  a mixed cell add as parallel conductors,
  :math:`1/D_\eta = \sum_m f_m/D_{\eta,m}` (the conductivities
  :math:`1/\eta_m` differ from :math:`1/D_{\eta,m}` by a constant) with :math:`f_m` the volume fractions,
  and ``eta`` multiplies the result. Cold or empty regions have
  :math:`D_\eta\to\infty`, so set a finite ``eta_max``: with the default
  the explicit time step underflows to zero there.
- ``braginskii``: the tensor diffusivity of a magnetized plasma, with
  :math:`D_\parallel` along :math:`\hat{b} = \vec{B}/|\vec{B}|` and
  :math:`D_\perp` across it,

  .. math::

       \vec{\mathcal{E}}_\eta = D_\parallel\vec{J}
         + (D_\perp - D_\parallel)(\mathsf{I} - \hat{b}\hat{b})\cdot\vec{J}.

  Each is ``eta`` times the ``spitzer`` diffusivity above (with the same
  mixing of materials) scaled by the dimensionless resistivities
  :math:`\alpha_\parallel(Z)` and :math:`\alpha_\perp(Z, x_e)` of Davies
  et al., *Phys. Plasmas* **28**, 012305 (2021), with the Hall parameter
  :math:`x_e = \omega_{ce}\tau_e` of the cell field. :math:`D_\perp` rises
  from :math:`D_\parallel` at :math:`x_e = 0` (about half the ``spitzer``
  value for :math:`Z = 1`) to the ``spitzer`` value for :math:`x_e\gg1`. The
  cross-field (wedge) term is left out. ``ccbulk::Deta`` holds
  :math:`D_\parallel`, which is treated as above, and
  ``ccbulk::Deta_aniso`` the positive semi-definite correction
  :math:`\mathsf{W} = (D_\perp - D_\parallel)(\mathsf{I} - \hat{b}\hat{b})`.
  The current is averaged from the edges to the cells, multiplied by
  :math:`\mathsf{W}` there and averaged back to the edges with the adjoint
  weights, so the correction to the EMF only removes energy, its heating
  :math:`\vec{J}\cdot\mathsf{W}\vec{J}` is deposited with the Poynting flux
  like the isotropic part, and :math:`\nabla\!\cdot\!\vec{B}` stays at
  round-off. In the implicit step the correction enters the operator on every
  grid, the multigrid levels included, with :math:`\mathsf{W}` restricted to
  them and its exact Jacobi diagonal on a uniform grid; only levels whose
  blocks are a single cell wide keep the isotropic operator, since the cell
  current reads two ghost layers. A broad spectrum of modes then takes fewer
  iterations than an isotropic run at :math:`D_\perp`, flat in resolution. The explicit time step uses :math:`D_\perp`. The model needs
  ``physics/ionization = true`` and ``parthenon/mesh/nghost`` of at least 2.

The curl-curl term needs :math:`D_\eta` on the edges, where the current lives.
The edge value is the control-volume weighted harmonic mean of the (up to
four) cells around the edge, :math:`D_{\eta,e} = V_e / \sum_c (V_{c,e}/D_{\eta,c})`.
A current along the edge crosses these cells in parallel, so their
conductances add, a low-:math:`D_\eta` conductor is not swamped by a
neighbouring vacuum cell, and a piecewise linear steady state across a layer
interface on an edge is exact. The grad-div term uses the mean of the two
cells on each face. In the implicit step both are coefficients of the solve
and are restricted to the multigrid levels. Strong contrasts raise the solver
iteration count only mildly: across two layers with a :math:`D_\eta` contrast of
:math:`10^6` and :math:`D_\eta\Delta t\,\lambda_\mathrm{max}\sim5\times10^7`,
BiCGSTAB takes about 10 iterations to a tolerance of :math:`10^{-12}`.

.. _`sec:gol-conduction`:

Electron Conduction
~~~~~~~~~~~~~~~~~~~

``electron_conduction = true`` adds an operator-split backward-Euler step for
the electron temperature after the resistive step,

.. math::

     E_e(T_e^{n+1}) - E_e^n = \Delta t\,\nabla\!\cdot\!\left(\kappa(T_e^{n+1})\nabla T_e^{n+1}\right),

with :math:`E_e` the electron internal energy of the ionization package
(Chapter :ref:`chap:ionization`), which supplies :math:`T_e` and the electron
heat capacity. It replaces ``ionization/electron_thermal_conduction``, the
linearized step with :math:`\kappa` and :math:`c_v` frozen at :math:`T^n`;
enabling both is an error. Ion conduction stays in the ionization package.
With a conductivity that rises steeply with :math:`T_e`, such as Spitzer–Härm,
a linearized step much longer than the explicit diffusion time lags a heat
front, which advances into cold material only at its cold conductivity. This
step instead solves the equation above fully nonlinearly, by up to
``electron_conduction_iterations`` iterations of the linear solve

.. math::

     \left[\rho c_v(T^k) - \Delta t\,\nabla\!\cdot\!\kappa(T^k)\nabla\right]\delta
       = E_e^n - E_e(T^k) + \Delta t\,\nabla\!\cdot\!\left(\kappa(T^k)\nabla T^k\right),
     \qquad T^{k+1} = T^k + \delta,

with the coefficients refreshed at each iterate (a lagged-coefficient
Jacobian, without the :math:`\partial\kappa/\partial T` terms, so convergence
is linear). An update that would lower :math:`T_e` by more than 90% is applied
as :math:`T_e\,e^{\delta/T_e}`, which keeps it positive. The iterations stop
when :math:`\sum|\delta|/\sum T_e` over the mesh falls below
``electron_conduction_tolerance``; otherwise the step continues from the last
iterate with a warning. The energies are then updated by the divergence of
the heat flux at the final iterate, not by :math:`\rho c_v\delta`, so the step
conserves energy to round-off whether or not it converged. One iteration
is the linearized step of the ionization package. The solver is BiCGSTAB
preconditioned by geometric multigrid (``parthenon/mesh/multigrid = true`` is
required), with its options in the ``<generalized_ohm/conduction_solver_params>``
block.

``electron_conductivity_model`` sets :math:`\kappa` in each cell:

- ``spitzer`` (default): ``electron_conductivity`` times the Spitzer–Härm
  conductivity of the ionization package, with its ``coulomb_logarithm``,
  ``zbar_floor`` and ``ion_number_density_floor``. The materials of a mixed
  cell add with their volume fractions (the arithmetic mean).
- ``constant``: :math:`\kappa` = ``electron_conductivity``.
- ``power_law``: :math:`\kappa = \kappa_0\,(T_e/T_0)^n`, with :math:`\kappa_0`
  = ``electron_conductivity``, :math:`T_0` =
  ``electron_conductivity_temperature`` and :math:`n` =
  ``electron_conductivity_exponent``.
- ``braginskii``: the conductivity tensor of a magnetized plasma,
  :math:`\kappa = \kappa_\perp\mathsf{I} + (\kappa_\parallel -
  \kappa_\perp)\hat{b}\hat{b}`, with :math:`\hat{b}` the direction of the
  cell field. :math:`\kappa_\parallel` is the ``spitzer`` conductivity and
  :math:`\kappa_\perp/\kappa_\parallel` is Braginskii's ratio (Rev. Plasma
  Phys. 1, 205, 1965, Table 2, interpolated in :math:`1/Z`) at the Hall
  parameter :math:`x_e = \omega_{ce}\tau_e` of each material, which falls from
  1 at :math:`x_e = 0` as about :math:`x_e^{-2}`. The cross-field (Righi–Leduc)
  part is not included. It needs ``physics/mhd = true`` and
  ``parthenon/mesh/nghost`` of at least 2, and at :math:`\vec{B} = 0` it is
  the ``spitzer`` model.

The face conductivity is the mean of the two cells. With
``electron_conduction_newton`` (the default) the Jacobian also has its derivative with
respect to :math:`T_e` in either cell, with :math:`\partial\kappa/\partial T_e
= s\,\kappa/T_e` and :math:`s` the exponent of the model in :math:`T_e` (0 for
``constant``, :math:`n` for ``power_law`` and 5/2 for ``spitzer``, neglecting
the dependence of the Coulomb logarithm and the ionization on :math:`T_e`).
For ``braginskii`` this is the derivative of :math:`\kappa_\perp`, with
:math:`x_e \propto T_e^{3/2}`, and the anisotropic part is lagged.
This Jacobian is not symmetric; the multigrid preconditioner keeps the
lagged-coefficient operator.

With ``braginskii`` the isotropic part :math:`\kappa_\perp` takes the face
fluxes above, and the correction :math:`(\kappa_\parallel -
\kappa_\perp)\hat{b}\hat{b} = \vec{a}\vec{a}^T/\Delta t` adds to each face
the mean over its two cells of :math:`\vec{a}(\vec{a}\cdot\nabla T_e)`, from
centered cell gradients and weighted by the cell volumes. Its divergence is
the adjoint of the cell gradient, so the correction is symmetric and positive
semi-definite, and vanishes on faces of zero area (the axis). It is part of
the residual and of the Jacobian on every grid: the multigrid levels restrict
:math:`\mathsf{W} = \vec{a}\vec{a}^T` (levels of single-cell blocks, which
cannot fill the two ghost layers of the stencil, keep :math:`\kappa_\perp`
only), and the Jacobi diagonal adds :math:`\tfrac{1}{2}(\sum_d
\sqrt{W_{dd}}/\Delta x_d)^2`. The Newton terms are on the leaf grid only. In ``conduction_aniso.py --noise 8`` (hydrogen at
:math:`10^7` K and :math:`10^{-3}` g/cm\ :sup:`3`), the linear iterations of a
nonlinear iteration (``electron_conduction_solver_iterations``) are

.. list-table::
   :header-rows: 1

   * - :math:`x_e`
     - :math:`\kappa_\parallel/\kappa_\perp`
     - :math:`32^2`
     - :math:`64^2`
   * - 0
     - 1
     - 10
     - 11
   * - 0.56
     - 2.0
     - 9
     - 9
   * - 1.7
     - 6.7
     - 10
     - 12
   * - 3.3
     - 14.5
     - 12
     - 16
   * - 6.7
     - 38
     - 11
     - 18

The iterations still grow with resolution at strong anisotropy, so the model
is meant for mild anisotropy, :math:`x_e \lesssim 1` and
:math:`\kappa_\parallel/\kappa_\perp \lesssim 10`.

Setting ``electron_flux_limiter`` to :math:`f > 0` limits the heat flux
smoothly. At the start of the step of the generalized Ohm's law each cell
gets :math:`\phi = 1/(1 + |q|/(f q_{fs}))` (``gol::heat_flux_ratio`` holds
:math:`|q|/(f q_{fs})`), with :math:`|q|` the Spitzer–Härm flux of
:math:`T_e^n` and :math:`q_{fs} = n_e k_B T_e \sqrt{k_B T_e/m_e}` the
free-streaming flux, both on the faces, :math:`q_{fs}` averaged over the two
cells, taking in each direction the larger ratio of the cell's two faces.
With ``braginskii``, :math:`|q|` includes the anisotropic correction. The
limiter needs ``electron_conduction``. :math:`\phi` is fixed for the step and multiplies every electron
coefficient, :math:`\kappa_\parallel`, :math:`\kappa_\perp`,
:math:`\kappa_\wedge` and :math:`\beta`, in both the field and the electron
steps, so the thermoelectric coupling stays well-posed, the operator stays
symmetric and the Newton iterations converge quadratically. The flux is
bounded by about :math:`f q_{fs}`, exceeded within a step by about the
relative change of :math:`T_e` in it.

The time step limits the change of :math:`T_e` across the step of the
generalized Ohm's law, from :math:`T_e^n`, to about
``fractional_change_scale`` of :math:`\max(T_e, T_\mathrm{floor})`, with
:math:`T_\mathrm{floor}` = ``T_scale_floor``.

``heat_wave.py`` in ``inputs/mhd`` runs the Zel'dovich heat wave of
:math:`\kappa \propto T^{5/2}` (``power_law``) against its self-similar
solution. At about 450 explicit diffusion times per step the linearized step
(``--iterations 1``) lags the front by a quarter, while the converged step
keeps it within a cell, in 5 to 11 Newton iterations per step
(``--newton``) or 16 to 35 Picard iterations.

Thermoelectric Coupling
~~~~~~~~~~~~~~~~~~~~~~~

``thermoelectric = true`` adds the thermal force of the electrons to Ohm's law
and the matching Peltier heat flux to the electron conduction, with the
coefficient :math:`\beta = \beta_\perp\mathsf{I} + (\beta_\parallel -
\beta_\perp)\hat{b}\hat{b}` of Braginskii's Table 2 (interpolated in
:math:`1/Z` like :math:`\kappa`; :math:`\beta_\parallel = 0.711` for
:math:`Z = 1`) at the Hall parameter of each material, mixed by volume. In
Riot units, with :math:`\chi = c/(\sqrt{4\pi}e)`, the Seebeck EMF and the
Peltier flux are

.. math::

     \vec{\mathcal{E}}_s = -\chi k_B\,\beta\cdot\nabla T_e, \qquad
     \vec{q}_\Pi = -\chi k_B\,T_e\,\beta\cdot\vec{J}.

Their work on the electrons, :math:`\vec{J}\cdot\vec{\mathcal{E}}_s -
\nabla\!\cdot\vec{q}_\Pi = \chi k_B T_e\nabla\!\cdot(\beta\vec{J})`, is the
Thomson heat, which vanishes for uniform :math:`\beta`. The cross-field
:math:`\beta_\wedge` part is left out here; its Nernst EMF and Ettingshausen
flux are the ``nernst`` and ``ettingshausen`` options below. It needs the
``braginskii`` resistivity with ``mode = implicit`` and ``electron_conduction =
true``.

The coupling is split between the two steps. :math:`\beta` is set with
:math:`D_\eta` at the start of the resistive step, from :math:`\vec{B}^n` and
:math:`T_e^n`, and stored as ``ccbulk::thermoelectric_perp`` :math:`= \chi
k_B\beta_\perp` and ``ccbulk::thermoelectric_aniso`` :math:`= \vec{s} =
\sqrt{\chi k_B(\beta_\parallel - \beta_\perp)}\,\hat{b}`. The cell EMF
:math:`-(\chi k_B\beta_\perp\nabla T_e^n + \vec{s}(\vec{s}\cdot\nabla
T_e^n))`, from centered cell gradients, is averaged to the edges like the
anisotropic resistive EMF and enters the right-hand side of the field solve,
:math:`\vec{B}^n - \Delta t\,\nabla\!\times\!\vec{\mathcal{E}}_s`, and the
final EMF and Poynting flux, so its work goes to the electrons with the Ohmic
heating and :math:`\nabla\!\cdot\!\vec{B}` stays at round-off. The
conduction step then adds the Peltier flux of the new cell current
:math:`\vec{J}^{n+1}` to its face fluxes, as the mean of
:math:`T_e\chi k_B\beta\cdot\vec{J}` over the two cells, which is the adjoint
of the centered gradient. It is evaluated at each iterate and lagged in the
Jacobian. Both energies are updated by the flux divergences, so the total
energy is conserved and the ion energy unchanged to round-off, and in space
the discrete Seebeck work and Peltier heating cancel like the continuous ones.
The split in time leaves a remainder of first order in :math:`\Delta t`, from
the change of :math:`T_e` over the step.

Biermann Battery
~~~~~~~~~~~~~~~~

``biermann = true`` adds the EMF of the electron pressure gradient,

.. math::

     \vec{\mathcal{E}}_B = -\chi k_B\,T_e\nabla\ln n_e,

which is :math:`-\chi\nabla p_e/n_e` less the gradient :math:`-\chi
k_B\nabla T_e`, which generates no field. It generates :math:`\partial_t\vec{B}
= \chi k_B\nabla T_e\times\nabla\ln n_e`, so it acts where the temperature
and density gradients cross, and it is a source, independent of
:math:`\vec{B}`. It needs ``mode = implicit`` and ionization, with any
resistivity model. :math:`T_e` and :math:`\ln n_e` (with :math:`n_e` floored at
the product of the ionization ``zbar_floor`` and ``ion_number_density_floor``)
of the start of the step are averaged from the cells to the nodes, and on the
edge from node :math:`a` to node :math:`b`, of length :math:`L`,

.. math::

     L\,\mathcal{E}_{B,ab} = -\chi k_B\,\tfrac12(T_a + T_b)(\ln n_b - \ln n_a).

The circulation around a face then telescopes, so no field is generated, to
round-off, where :math:`T_e` is uniform, :math:`n_e` is uniform or :math:`T_e`
is affine in :math:`\ln n_e`. With the Seebeck EMF it enters the right-hand
side of the field solve and the final EMF and Poynting flux, so its work goes to
the electrons with the Ohmic heating. Unresolved shocks generate field that does
not converge with resolution (Graziani et al. 2015), and no shock switch is
applied yet.

Nernst Effect
~~~~~~~~~~~~~

``nernst = true`` adds the cross-field thermoelectric EMF,

.. math::

     \vec{\mathcal{E}}_N = -\chi k_B\,\beta_\wedge\,\hat{b}\times\nabla T_e
     = -\vec{u}_N\times\vec{B}, \qquad
     \vec{u}_N = -\nu\,\nabla_\perp T_e, \qquad
     \nu = \frac{\beta_\wedge}{x_e}\frac{k_B\tau_e}{m_e},

so the field is advected down the electron temperature gradient at the Nernst
velocity :math:`\vec{u}_N`, out of hot regions. :math:`\beta_\wedge/x_e`, from
the rational fit of Braginskii's Table 2 used for the thermoelectric
coefficient, is finite at :math:`x_e = 0`, so :math:`\nu` (stored as
``ccbulk::nernst_coefficient``, mixed by volume over the materials) and
:math:`\vec{u}_N` are finite at :math:`\vec{B} = 0`, where :math:`\nabla_\perp
= \nabla`. It needs the ``braginskii`` resistivity with ``mode = implicit``.

:math:`\vec{u}_N` is set in the cells from :math:`\vec{B}^n` and the centered
gradient of :math:`T_e^n` of the Seebeck EMF, and averaged to the edges like the
anisotropic resistive EMF. On the :math:`\mathcal{E}_n` edges, with
:math:`(n, p, q)` cyclic,

.. math::

     \mathcal{E}_{N,n} = -(u_p B_q - u_q B_p),

with :math:`B_q` of the face upwind along :math:`p` and :math:`B_p` of the face
upwind along :math:`q`, the donor-cell EMF of kinematic constrained transport.
It is explicit in :math:`\vec{B}^n`: with the Seebeck and Biermann EMFs it
enters the right-hand side of the field solve and the final EMF and Poynting
flux, so its work goes to the electrons and :math:`\nabla\!\cdot\!\vec{B}`
stays at round-off. The package then limits the time step to
:math:`\Delta t \le C / \max\sum_d |u_{N,d}|/\Delta x_d`, with the ``cfl``
:math:`C` of the ``<hydro>`` block.

Ettingshausen Effect
~~~~~~~~~~~~~~~~~~~~

``ettingshausen = true`` adds the cross-field part of the Peltier heat flux,

.. math::

     \vec{q}_E = -\chi k_B\,T_e\,\beta_\wedge\,\hat{b}\times\vec{J}
     = -\nu\,T_e\,\vec{B}\times\vec{J},

with the :math:`\nu` of the Nernst effect. By the Onsager relations the
Peltier coefficient is the :math:`\beta` of the thermal force, at the same
field, so the sign of the cross-field part is that of the Nernst EMF, as in
Braginskii's heat flux. Across a field :math:`B_z(x)`, the flux
:math:`-\nu T_e\,\partial_x(B^2/2)\,\hat{x}` carries heat down the magnetic
pressure gradient. The cross-field parts produce no entropy, and, unlike the
symmetric part, the Nernst work and the Ettingshausen heating do not cancel:
they exchange energy reversibly between the field and the electrons. It needs
``thermoelectric = true``.

:math:`\nu` is set with :math:`\beta` at the start of the resistive step, and
the conduction step adds :math:`\nu\vec{B}\times\vec{J}` of the cell field
and current of :math:`\vec{B}^{n+1}` to the cell Peltier flux, so the flux is
evaluated at each iterate of :math:`T_e` and lagged in the Jacobian like the
rest of the Peltier flux, and both energies are updated by its divergence. It
has no time step limit of its own.

Righi–Leduc Effect
~~~~~~~~~~~~~~~~~~

``righi_leduc = true`` adds the cross-field part of the electron heat flux,

.. math::

     \vec{q}_{RL} = -\kappa_\wedge\,\hat{b}\times\nabla T_e
     = \nabla\times(T_e\vec{w}) + T_e\vec{u}, \qquad
     \vec{w} = \kappa_\wedge\hat{b}, \qquad \vec{u} = -\nabla\times\vec{w},

which is perpendicular to both the field and the temperature gradient, so it
produces no entropy. :math:`\kappa_\wedge` is the Spitzer–Härm
:math:`\kappa_\parallel` times the ratio :math:`\kappa_\wedge/\kappa_\parallel`
of Braginskii's table used for the ``braginskii`` conductivity, mixed by volume
over the materials, and is zero at :math:`\vec{B} = 0`. It needs
``electron_conductivity_model = braginskii``.

The divergence-free part :math:`\nabla\times(T_e\vec{w})` drops out of the
energy equation, so the flux is taken in its advective form :math:`T_e\vec{u}`:
:math:`\vec{w}` is set in the cells (``gol::righi_leduc``) from
:math:`\vec{B}^{n+1}` and :math:`T_e^n` at the start of the conduction step,
averaged to the edges like the anisotropic resistive EMF and corrected at
fine–coarse boundaries like an EMF, and :math:`\vec{u}` on the faces
(``gol::righi_leduc_velocity``) is its discrete curl, which has no discrete
divergence on any level, so a uniform :math:`T_e` is left unchanged to
round-off with mesh refinement too. The face flux is :math:`u_f` times
the upwind :math:`T_e^n`, explicit and first order, and is added to the
residual and to the final fluxes, so both energies are updated by its
divergence and :math:`T_e` keeps within its range. The package then limits the
time step to :math:`\Delta t \le C\min 2V\rho c_{v,e}/\sum_f |u_f| A_f`, with
the ``cfl`` :math:`C` of the ``<hydro>`` block. Dropping the divergence-free
part changes the flux through the boundary of a domain that is not periodic.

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
   * - ccbulk::aniso_resistive_emf
     - :math:`\mathsf{W}\vec{J}`
     - 3
     - Cell, Derived, OneCopy; cell-centered anisotropic EMF of the ``braginskii`` model (scratch). Also OperatorSplit with implicit resistivity.
   * - ccbulk::thermoelectric_perp, ccbulk::thermoelectric_aniso
     - :math:`\chi k_B\beta_\perp`, :math:`\vec{s}`
     - 1, 3
     - Cell, Derived, OneCopy, OperatorSplit; thermoelectric coefficient :math:`\chi k_B\beta = \chi k_B\beta_\perp\mathsf{I} + \vec{s}\vec{s}^T`. ``thermoelectric`` only.
   * - ccbulk::seebeck_emf
     - :math:`\vec{\mathcal{E}}_s`
     - 3
     - Cell, Derived, OneCopy, OperatorSplit; cell-centered Seebeck EMF (scratch). ``thermoelectric`` only.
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
   * - gol::Daniso, gol::aniso_flux
     - :math:`\mathsf{W}`, :math:`\mathsf{W}\nabla T`
     - 6, 3
     - Cell, Derived, OneCopy, OperatorSplit; anisotropic correction :math:`\mathsf{W} = \Delta t\,(\kappa_\parallel - \kappa_\perp)\hat{b}\hat{b}` of the ``braginskii`` model (not the full tensor), in Voigt order (xx, yy, zz, yz, zx, xy), and its cell flux (scratch, Vector). ``Daniso`` is also GMGRestrict and FillGhost. ``braginskii`` only.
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
