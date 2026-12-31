.. _`chap:raddiffusion`:

Radiation Diffusion (P1)
========================

The ``multigroup_diffusion`` package is an implicit, multigroup radiation transport solver built on the *P1* (first-moment) closure. Despite its name, it is not a pure diffusion solver: it evolves both the group radiation energy density and the group radiation flux, coupling them so the scheme behaves as free-streaming transport in the optically thin limit and as diffusion in the optically thick limit. It couples the radiation field to the material internal energy through emission and absorption, and — like the discrete-ordinates transport package (Chapter :ref:`chap:radtransport`) — it takes its frequency group structure and its opacities from the materials package (Chapter :ref:`chap:materials`).

.. note::

  Radiation diffusion and discrete-ordinates radiation transport
  (Chapter :ref:`chap:radtransport`) are mutually exclusive: at most
  one may be enabled. Both require hydrodynamics.

Governing Equations
-------------------

The P1 Moment System
~~~~~~~~~~~~~~~~~~~~

For each frequency group :math:`g` the package evolves two moments of the specific intensity: the group radiation energy density :math:`E_g` (cell-centered, field ``rmg::Egroup``) and the group radiation flux :math:`\vec{F}_g` (face-centered, field ``rmg::Fgroup``). Writing :math:`c` for the speed of light, :math:`a` for the radiation constant, and :math:`\sigma_{a,g}` for the cell group-mean absorption coefficient (aggregated from the per-material opacities exactly as in Section :ref:`sec:rad-opacity`), the moment system is

.. math::

     \frac{\partial E_g}{\partial t} + \nabla\!\cdot\!\vec{F}_g
       &= c\,\sigma_{a,g}\left(B_g(T) - E_g\right), \\[2pt]
     \frac{1}{c}\frac{\partial \vec{F}_g}{\partial t} + \frac{c}{3}\,\nabla E_g
       &= -\,\sigma_{t,g}\,\vec{F}_g ,

where :math:`\sigma_{t,g}` is the group total (absorption plus scattering) coefficient and :math:`B_g(T)` is the group-integrated Planck function (below). The factor :math:`\tfrac{1}{3}` in the flux equation is the Eddington factor of the P1 closure — the assumption that the radiation pressure tensor is isotropic, :math:`\mathsf{P}_g = \tfrac{1}{3}E_g\,\mathsf{I}`. Retaining the time derivative of the flux keeps the system hyperbolic (a finite signal speed), so it reduces to free-streaming transport when :math:`\sigma_{t,g}` is small and to the diffusion limit :math:`\vec{F}_g \to -\tfrac{c}{3\sigma_{t,g}}\nabla E_g` when :math:`\sigma_{t,g}` is large.

Implicit Discretization
~~~~~~~~~~~~~~~~~~~~~~~

Both moments are advanced implicitly over the step :math:`\Delta t`. Eliminating the updated flux from the discretized momentum equation yields, per group, an implicit update for :math:`E_g` of the form

.. math::

     E_g^{n+1} - \nabla\!\cdot\!\left(D_g\,\nabla E_g^{n+1}\right)
       = E_g^{n} + \text{(lagged flux, emission/absorption)} ,

where the effective diffusion coefficient carries the P1 flux relaxation in its denominator,

.. math::

     D_g = \frac{(c\,\Delta t)^2}{3\left(1 + c\,\Delta t\,\sigma_{t,g}^{\text{face}}\right)} .

The face total opacity :math:`\sigma_{t,g}^{\text{face}}` is the harmonic mean of the two adjacent cell values. The updated flux is then reconstructed from the new energy density and the lagged flux, each attenuated by the same :math:`1/(1 + c\,\Delta t\,\sigma_{t,g}^{\text{face}})` factor. This relaxation is what limits the flux to physical values as the opacity grows; it plays the role a Levermore-style flux limiter would in a classical flux-limited-diffusion scheme.

Emission and Matter Coupling
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The emission term drives the radiation toward a Planck spectrum at the material temperature :math:`T`. The group-integrated Planck function is

.. math::

     B_g(T) = a\,T^4\left[\Phi\!\left(\frac{h\nu_g}{k_B T}\right)
                        - \Phi\!\left(\frac{h\nu_{g-1}}{k_B T}\right)\right],

where :math:`\Phi(x) = \tfrac{15}{\pi^4}\int_0^{x} y^3/(e^y-1)\,\mathrm{d}y` is the normalized cumulative Planck fraction, evaluated in closed form with polylogarithms. Energy removed from (or added to) the radiation field is exchanged with the material internal energy so that total energy is conserved; the coupled matter temperature and the group energies are found together by the non-linear iteration described below.

The temperature the radiation couples to depends on the physics configuration. In a run without ionization the package couples to the bulk material temperature and updates the bulk internal energy; when the ionization package (Chapter :ref:`chap:ionization`) is active it instead couples to the *electron* temperature and electron internal energy, so radiation exchanges energy with the electrons.

Frequency Groups and Opacities
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The number of frequency groups :math:`N_\nu` and the group boundaries are *not* inputs of this package: they are owned by the materials package and resolved from the ``<materials>`` block, the opacity tables, or a grey default, exactly as described in Section :ref:`sec:mat-group-structure`. The absorption and scattering coefficients :math:`\sigma_{a,g}`, :math:`\sigma_{t,g}` are likewise built from the per-material opacity models of Section :ref:`sec:mat-opacity` and combined into cell coefficients by the volume-fraction aggregation of Section :ref:`sec:rad-opacity`. A grey run is simply the single-group case.

Numerical Method
----------------

The package is applied as an *operator-split* step after the hydrodynamic update on each cycle. The step solves, in every cell and group, the backward Euler equations

.. math::

     R_{E,g} &= E_g - E_g^{n} - S_g(T, E_g) + \nabla\!\cdot\!\left(c\,\Delta t\,\vec{F}_g^{n+1}\right) = 0, \\[2pt]
     R_T &= E_{\text{gas}}(T) - E_{\text{gas}}(T^n) + \textstyle\sum_g S_g(T, E_g) = 0,

where :math:`S_g` is the emission minus absorption over the step and :math:`c\,\Delta t\,\vec{F}_g^{n+1} = -D_g\nabla E_g + c\,\Delta t\,\vec{F}_g^{n}/(1 + c\,\Delta t\,\sigma_{t,g}^{\text{face}})` is the flux of the implicit discretization above. The opacities in :math:`D_g` and in the lagged flux term are evaluated once per step at :math:`T^n`, as are :math:`E_{\text{gas}}(T^n)` (``Egas0``) and the diffusion part of the stencil diagonal (``diag_D``).

The flux is assembled in one place: the diffusive flux, the gradient correction at fine-coarse faces, the lagged flux term, and one flux correction round, so that the coarse side of a fine-coarse face carries the restricted fine flux. Every update that reads a flux divergence uses this flux, and the final :math:`\vec{F}_g^{n+1}` is set from it, so the step is conservative on adaptive meshes.

Non-linear iteration
~~~~~~~~~~~~~~~~~~~~

A non-linear *pass* runs the stages of ``nonlinear_schedule``, a string of the tokens

* ``L``, a global linearized solve. The equations are linearized about the current :math:`(E, T)`, the temperature change is eliminated cell by cell, and the resulting system for the group energies is solved with a Parthenon **BiCGSTAB** Krylov solver preconditioned by **geometric multigrid**. :math:`E` and :math:`T` are then updated together.
* ``J``, ``jacobi_nriter`` cell-local Newton iterations on :math:`(R_E, R_T)` with the neighbour energies held fixed. The cell's own coupling through the flux is part of the pivot, :math:`1 + \tau_g + D^{\text{diag}}_g`, where :math:`\tau_g` is the linearized absorption.

The default, ``LJ``, follows each global solve with a cheap local relaxation of the stiff matter coupling. Ghost values of :math:`E` and :math:`T` are exchanged between stages. At most ``nriter`` passes are made. With ``nr_convergence = residual`` (the default) the step has converged when the relative L1 change of a pass, :math:`\max(\sum|\Delta E|/\sum E,\ \sum|\Delta T|/\sum T)`, is below ``nr_tolerance``. With ``nr_test = last`` (the default) the change is that of the pass's last stage only, the local relaxation after the global solve with ``LJ``; ``nr_test = pass`` measures the change over the whole pass, which is larger and stops sooner at a given tolerance. ``nr_convergence = dT`` keeps the older test on the L2 norm of the scaled temperature change of a Newton step, and needs a schedule of ``L`` tokens only. A step that does not converge in ``nriter`` passes is reported with a warning and counted, and it completes with the last iterate.

With ``initial_guess = extrapolate`` (the default) a step starts from :math:`E` and :math:`T` advanced by the previous step's change, scaled by :math:`\Delta t / \Delta t_{\text{prev}}`. The extrapolation is in the logarithm, so it keeps both positive, and it changes a value by at most a factor of 2. The first step, and the first step after a restart, start from the old state.

After the passes, a *fixed flux update* runs ``local_nriter`` cell-local Newton iterations with the flux divergence of the converged state held fixed (``local_nriter = 0`` turns it off). It removes the remaining cell-local residual without changing the fluxes, so the energy change of each cell balances its net flux. It is skipped after an unconverged step, where it would be an explicit diffusion update that is unstable in optically thin cells. Recovering from an unconverged step, for example by retrying with a smaller time step, is not yet implemented.

The linear tolerance is set per step when ``linear_tolerance_mode = energy`` (the default): BiCGSTAB stops when :math:`\mathrm{rms}(r_g/d_g)`, the error a local update makes from the residual :math:`r_g` with local pivot :math:`d_g`, is below ``linear_energy_tolerance`` :math:`\times\ \mathrm{rms}(E^n)`. There is no relative test in this mode. With ``linear_tolerance_mode = solver`` the tolerances of ``<diffusion/linear_solver_params>`` are used as given. The linear solver's other controls (iteration and cycle limits, smoothers) live in that block and are parsed by Parthenon.

Boundary conditions for the radiation energy are selected with ``boundary_condition``: a fixed-temperature (Robin) condition, a zero-flux (reflecting) condition, or a time-dependent ``double_shell`` drive.

Input Parameters
----------------

Radiation diffusion is enabled with ``multigroup_diffusion`` ``= true`` in the ``<physics>`` block (Section :ref:`sec:physics-block`); ``hydro`` must also be enabled, and ``radiation_transport`` must be off. Its controls live in the ``<diffusion>`` block.

.. list-table:: Principal parameters in the ``<diffusion>`` block.
   :class: wraptable
   :header-rows: 1
   :widths: 25 12 18 45

   * - Parameter
     - Type
     - Default
     - Description
   * - boundary_condition
     - string
     - ``constant_temperature``
     - Radiation boundary: ``constant_temperature``, ``zero_flux``, or ``double_shell``.
   * - boundary_T
     - list
     - ``1e5``
     - Boundary temperature(s) in K; a single value applies to all six faces, or give one per face.
   * - update_temperature
     - bool
     - ``false``
     - Update the matter temperature from radiation exchange within the implicit solve (enables inter-group coupling terms).
   * - nonlinear_schedule
     - string
     - ``LJ``
     - Stages of a non-linear pass: ``L`` is a global linearized solve, ``J`` a cell-local Newton relaxation with the neighbours held fixed.
   * - nriter
     - int
     - ``20``
     - Maximum number of non-linear passes.
   * - nr_convergence
     - string
     - ``residual``
     - Convergence test: ``residual`` (relative L1 change of :math:`E` and :math:`T` over a pass) or ``dT`` (L2 norm of the scaled temperature change, ``L`` schedules only).
   * - nr_test
     - string
     - ``last``
     - Change the ``residual`` test measures: ``last``, that of the pass's last stage, or ``pass``, that of the whole pass.
   * - nr_tolerance
     - Real
     - ``1e-6``
     - Tolerance of the convergence test.
   * - initial_guess
     - string
     - ``extrapolate``
     - Starting iterate of a step: ``extrapolate`` (the previous step's change, scaled by the time step ratio) or ``none`` (the old state).
   * - jacobi_nriter
     - int
     - ``1``
     - Cell-local Newton iterations per ``J`` stage.
   * - local_nriter
     - int
     - ``1``
     - Cell-local Newton iterations of the final fixed flux update (``0`` turns it off).
   * - linear_tolerance_mode
     - string
     - ``energy``
     - ``energy``: per-step absolute linear tolerance from :math:`\mathrm{rms}(E^n)` on the local error norm. ``solver``: the tolerances of ``<diffusion/linear_solver_params>``.
   * - linear_energy_tolerance
     - Real
     - ``1e-5``
     - Linear tolerance relative to :math:`\mathrm{rms}(E^n)` with ``linear_tolerance_mode = energy``.
   * - print_per_nr_step
     - bool
     - ``false``
     - Print Newton-iteration convergence to screen.
   * - opacity_rho_min
     - Real
     - *tiny*
     - Density floor used when evaluating opacities.
   * - opacity_temp_min
     - Real
     - *tiny*
     - Temperature floor used when evaluating opacities.
   * - a_radiation
     - Real
     - *CGS :math:`a`*
     - Radiation constant (defaults to the CGS value).
   * - c_light
     - Real
     - *CGS :math:`c`*
     - Speed of light (defaults to the CGS value).
   * - report_timings
     - bool
     - ``false``
     - Report a solver timing breakdown at the end of the run.
   * - history_file
     - string
     - (none)
     - If set, rank 0 writes one line per non-linear pass: the L1 changes of :math:`E` and :math:`T`, the L2 temperature change (``dT`` test only), the step's linear iterations so far and whether the pass converged.
   * - energy_diag_file
     - string
     - (none)
     - If set, rank 0 writes one line per step of the energy balance: the gas, radiation and internal energy changes and the net outflow :math:`c\,\Delta t\,A\,F` through the boundary.

.. list-table:: Time-step controls in the ``<diffusion>`` block.
   :class: wraptable
   :header-rows: 1
   :widths: 25 12 18 45

   * - Parameter
     - Type
     - Default
     - Description
   * - cfl
     - Real
     - *large*
     - CFL number for the radiation step vote; the large default effectively lets the temperature heuristic below govern the step.
   * - temperature_fractional_change_target
     - Real
     - ``0.1``
     - Target fractional temperature change per step.
   * - timestep_min_temperature
     - Real
     - ``1.0``
     - Minimum zone temperature considered in the step vote.
   * - timestep_temperature_scale
     - Real
     - ``0.0``
     - Additive temperature offset in the step estimate.
   * - maximum_timestep_reduction_factor
     - Real
     - ``2.0``
     - Largest per-step reduction the radiation vote may impose.

.. list-table:: Refinement controls in the ``<diffusion>`` block (adaptive runs).
   :class: wraptable
   :header-rows: 1
   :widths: 25 12 18 45

   * - Parameter
     - Type
     - Default
     - Description
   * - amr_threshold
     - Real
     - ``0.0``
     - Dimensionless threshold on :math:`|\nabla T|/T` for tagging.
   * - amr_min_temperature
     - Real
     - ``0.0``
     - Minimum temperature for a cell to be tagged.
   * - amr_min_density
     - Real
     - ``0.0``
     - Minimum density for a cell to be tagged.
   * - derefine_radius
     - Real
     - ``-1.0``
     - Force derefinement outside this radius (:math:`\le 0` disables).

The linear solver is configured in a dedicated block; its keys are those of the Parthenon BiCGSTAB/multigrid solver.

.. list-table:: Linear-solver parameters (``<diffusion/linear_solver_params>``).
   :class: wraptable
   :header-rows: 1
   :widths: 25 12 18 45

   * - Parameter
     - Type
     - Default
     - Description
   * - (various)
     - —
     - —
     - Krylov/multigrid tolerances, iteration and V-cycle limits, parsed by Parthenon’s solver classes.

Opacities and the frequency group structure are *material* properties, set in each material’s opacity block and the ``<materials>`` block respectively; see Section :ref:`sec:mat-opacity` and Section :ref:`sec:mat-group-structure`.

Registered Fields
-----------------

The package registers the fields in the table below under the ``rmg::`` (radiation-multigroup) prefix; all carry the OperatorSplit flag. The two evolved moments are ``Egroup`` (with fluxes) and the face-centered ``Fgroup``; the remainder are the diffusion coefficient, the linearized-operator scratch, the group-mean opacities, and cached geometry for the multigrid hierarchy. Each group field carries :math:`N_\nu` components. The matter fields it exchanges energy with (bulk or electron temperature and internal energy) are owned by the hydro and ionization packages.

.. list-table:: Principal fields registered by the radiation diffusion package.
   :class: wraptable
   :header-rows: 1
   :widths: 30 14 16 40
   :name: tab:raddiff-fields

   * - Field
     - Symbol
     - Components
     - Metadata / description
   * - rmg::Egroup
     - :math:`E_g`
     - :math:`N_\nu`
     - Cell, Independent, FillGhost, WithFluxes, GMGRestrict, GMGProlongate, NodeMemAligned, OperatorSplit; group radiation energy density.
   * - rmg::Fgroup
     - :math:`\vec{F}_g`
     - :math:`N_\nu`
     - Face, Independent, Flux, CellMemAligned, OperatorSplit; group radiation flux.
   * - rmg::D
     - :math:`D_g`
     - :math:`N_\nu`
     - Face, Independent, OneCopy, GMGRestrict, FillGhost, OperatorSplit; P1 diffusion coefficient.
   * - rmg::diag_loc
     - —
     - :math:`N_\nu`
     - Cell, Independent, OneCopy, GMGRestrict, FillGhost, NodeMemAligned, OperatorSplit; local diagonal of the linear operator.
   * - rmg::sigma, dSdT
     - —
     - :math:`N_\nu`
     - Cell, Independent, OneCopy, GMGRestrict, NodeMemAligned, OperatorSplit; source-linearization scratch.
   * - rmg::kappa_cell
     - :math:`\sigma_{t,g}`
     - :math:`N_\nu`
     - Cell, Derived, OneCopy, NodeMemAligned, OperatorSplit; cell group total opacity.
   * - rmg::kappa_face
     - :math:`\sigma_{t,g}^{\text{face}}`
     - :math:`N_\nu`
     - Face, Derived, OneCopy, OperatorSplit; face group total opacity.
   * - rmg::diag_D
     - :math:`D^{\text{diag}}_g`
     - :math:`N_\nu`
     - Cell, Derived, OneCopy, NodeMemAligned, OperatorSplit; diffusion part of the stencil diagonal, :math:`\sum_{\text{faces}} D_g A/(\Delta x\,V)`, for the ``J`` pivot.
   * - rmg::temperature0
     - :math:`T^{n}`
     - 1
     - Cell, Derived, OneCopy, OperatorSplit; matter temperature at the start of the step.
   * - rmg::dTc
     - :math:`\Delta T`
     - 1
     - Cell, Derived, OneCopy, OperatorSplit; temperature scratch: the linearized and then the scaled temperature change of an ``L`` stage, and the entry temperature of a cell-local Newton stage.
   * - rmg::Egas0
     - :math:`E_{\text{gas}}(T^n)`
     - 1
     - Cell, Derived, OneCopy, OperatorSplit; gas energy at the start of the step temperature.
   * - rmg::face_area, DeltaX
     - —
     - 1
     - Face, Derived, OneCopy, OperatorSplit; cached face area and cell spacing.
   * - rmg::volume
     - —
     - 1
     - Cell, Derived, OneCopy, NodeMemAligned, OperatorSplit; cached cell volume.

..

   The ``flux_limit`` parameter (default ``true``) is accepted for historical reasons but does not currently alter the solve; the flux limiting in effect is the P1 relaxation :math:`1/(1+c\,\Delta t\,\sigma_{t,g})` built into the update above.

Example
-------

A grey radiation-diffusion run with a fixed-temperature boundary, driven into material ``0``:

.. code:: python

   riot.input("physics", hydro=True, multigroup_diffusion=True)

   riot.input("material0", label="mat0",
              eos_type="IdealGas", Gamma=1.6667, Cv=1.0e12,
              opac_a="constant", kappa_a=1.0e2)   # grey absorption opacity

   riot.input("diffusion",
              boundary_condition="constant_temperature",
              boundary_T=1.0e6,    # 10^6 K wall on every face
              nriter=5,
              nr_tolerance=1.0e-6)
