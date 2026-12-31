.. _`chap:ionization`:

Ionization
==========

The ``ionization`` package extends RIOT to partially ionized plasmas with a two-temperature (2T) description in which the ions and free electrons carry separate temperatures and internal energies. Each material must supply a separate electron equation of state.

Enabling ionization does two distinct things, and the organization of this chapter follows that split. First, it *establishes the 2T plasma state*: the mean ionization state :math:`\bar{Z}`, the free-electron number density :math:`n_e`, and a separate electron energy and temperature :math:`T_e` alongside the ion temperature :math:`T_i`. No other package produces these quantities. Second, it provides a family of optional *transport processes defined on that state* — electron–ion energy exchange, electron and ion thermal conduction, and ion viscosity. These share a common character: each is an independent physical process with its own governing equation, but each closes on the *same* plasma variables (:math:`n_e`, :math:`T_e`, :math:`T_i`, :math:`\bar{Z}`), which is why they live in one package and one input block rather than in separate packages. Each is turned on by its own switch in the ``<ionization>`` block and, having no plasma state to act on otherwise, requires ionization to be enabled.

The subsections below treat the state-defining physics first (energy/pressure splitting and the mean ionization state), then each transport process in turn, each with the specific equation it solves.

Governing Equations
-------------------

Energy and Pressure Splitting
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Ionization is a *per-material* property closed on a shared electron temperature. Each material :math:`m` carries its own mean ionization state :math:`\bar{Z}_m`, electron internal energy :math:`u_{e,m}`, and electron pressure :math:`p_{e,m}`; these aggregate to bulk electron quantities that split the bulk energy and pressure,

.. math::

     E = u_i + u_e + \tfrac{1}{2}\rho|\vec{v}|^2, \qquad
     p = p_i + p_e .

Here :math:`u_i`, :math:`u_e` are the bulk ion and electron internal-energy densities and :math:`p_i`, :math:`p_e` the corresponding bulk pressures. Following the aggregation rules of Section :ref:`sec:permat-bulk`, the bulk electron energy is a cell-averaged sum of per-material electron energy densities while the bulk electron pressure is a volume-fraction-weighted sum,

.. math::

     u_e = \sum_m \bar\rho_m\,e_{e,m}(\rho_m, T_e), \qquad
     p_e = \sum_m f_m\,p_{e,m}(\rho_m, T_e),

with each material’s electron specific energy :math:`e_{e,m}` and pressure :math:`p_{e,m}` supplied by its own electron equation of state.

Crucially, the electron temperature :math:`T_e` is a *single bulk* quantity shared by all materials: it is found by a root solve enforcing that the per-material electron energies sum to the transported bulk electron energy,

.. math::

     u_e = \sum_m \bar\rho_m\,e_{e,m}(\rho_m, T_e),

which is the electron-side analogue of the PTE temperature equilibrium.

Electron Energy Transport
~~~~~~~~~~~~~~~~~~~~~~~~~

By default the electron internal energy is advected with the flow and does :math:`p\,\mathrm{d}V` work against the electron pressure,

.. math::

     \frac{\partial u_e}{\partial t} + \nabla\!\cdot\!\left(u_e\vec{v}\right) = -\,p_e\,\nabla\!\cdot\!\vec{v} .

Alternatively the package can instead advance a conserved electron *entropy* density :math:`s_e` (which assumes an ideal electron gas and avoids the volumetric work source),

.. math::

     \frac{\partial s_e}{\partial t} + \nabla\!\cdot\!\left(s_e\vec{v}\right) = 0 ,

converting between :math:`s_e` and :math:`u_e` as needed. The choice is controlled by ``advect_electron_entropy``.

Electron–Ion Energy Exchange
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When ``electron_ion_coupling`` is enabled, the (bulk) electron and ion temperatures relax toward a common value on a coupling time scale :math:`\tau_{ei}`,

.. math::

     \rho c_{v,i}\,\frac{\partial T_i}{\partial t} &= \frac{T_e - T_i}{\tau_{ei}}, \\
     \rho c_{v,e}\,\frac{\partial T_e}{\partial t} &= \frac{T_i - T_e}{\tau_{ei}} ,

integrated with a first-order exponential (analytic) update so the equilibrium :math:`T_e = T_i` is recovered stably for any step size. In a mixed cell the heat capacities :math:`\rho c_{v,i}`, :math:`\rho c_{v,e}` and the coupling rate are formed as volume-fraction-weighted sums over the per-material contributions (evaluated at :math:`T_e`, :math:`T_i` and each material’s :math:`\rho_m`, :math:`\bar{Z}_m`), so a single bulk relaxation represents the whole cell. The coupling time may be a user-supplied constant (``tau_ei``) or the Landau–Spitzer form (Blancard et al., *High Energy Density Phys.* **9**, 247, 2013),

.. math::

     \tau_{ei} = \frac{3\,m_e m_i}{8\sqrt{2\pi}\,n_i \bar{Z}^2 e^4}\,
                 \frac{\left(k_B T_e/m_e + k_B T_i/m_i\right)^{3/2}}{\ln\Lambda} ,

with the Coulomb logarithm :math:`\ln\Lambda` selected by ``coulomb_logarithm``.

Mean Ionization State
~~~~~~~~~~~~~~~~~~~~~

The mean ionization state is computed *per material*: for each material :math:`m`, :math:`\bar{Z}_m` is evaluated from the Thomas–Fermi statistical model with the fit of More (UCRL-84991, 1981; see Salzmann, *Atomic Physics in Hot Plasmas*, 1998), using that material’s atomic number :math:`Z_{\text{nuc},m}`, atomic mass, and material-averaged density :math:`\rho_m`, evaluated at the shared bulk electron temperature :math:`T_e`,

.. math::

     \bar{Z}_m = Z_{\text{nuc},m}\,f(x_m), \qquad x_m = \alpha\,Q_m^{\beta}.

The per-material ionization states set the free-electron number density :math:`n_e = \sum_m \bar\rho_m\,\bar{Z}_m/m_{\text{nuc},m}`. Setting ``fully_ionized`` forces :math:`\bar{Z}_m = Z_{\text{nuc},m}`.

Thermal Conduction
~~~~~~~~~~~~~~~~~~

Optionally, electron and/or ion heat conduction are solved as implicit diffusion equations on the shared bulk temperature,

.. math::

     \rho c_v\,\frac{\partial T}{\partial t} = \nabla\!\cdot\!\left(\kappa\,\nabla T\right) ,

where :math:`c_v` is the specific heat of the conducting species (electrons or ions; see below for the actual discrete form). In a mixed cell the effective electron conductivity combines the per-material conductivities :math:`\kappa_m`, each evaluated at the shared bulk temperature with that material’s :math:`\rho_m` and :math:`\bar{Z}_m`, by one of three averages (``electron_conductivity_model``): the volume-fraction-weighted arithmetic mean (``spitzer_volume_average_arithmetic``, the default), the volume-fraction-weighted harmonic mean (``spitzer_volume_average_harmonic``), or the mean weighted by each material's share of the free electrons, :math:`f_m n_{e,m}/n_e` (``spitzer_electron_number_density_average``). The ion conductivity is the volume-fraction-weighted arithmetic mean. The per-material electron conductivity :math:`\kappa_{e,m}` defaults to the Spitzer–Härm form (Molvig, Simakov & Vold, *Phys. Plasmas* **21**, 092709, 2014),

.. math::

     \kappa_{e,m} = \frac{\alpha(\bar{Z}_m)}{\bar{Z}_m}\,\frac{8}{\pi^{3/2}}\,
                \frac{k_B^{7/2}}{e^4\sqrt{m_e}}\,\frac{T_e^{5/2}}{\ln\Lambda},
     \qquad \alpha(\bar{Z}_m) = \frac{1}{1 + 3.3/\bar{Z}_m},

and the per-material ion conductivity :math:`\kappa_{i,m}` to the Braginskii form. Either may instead be set to a constant. The electron heat flux can optionally be limited to a fraction of the free-streaming flux (see *Electron heat-flux limiter* below).

The electron and ion equations are solved by separate operator-split steps, in the order hydro, electron–ion coupling, electron conduction, ion conduction. The two paths share the same implementation and differ only in the temperature they act on (:math:`T_e` or :math:`T_i`), in the energy they update (the electron internal energy, or the ion internal energy, i.e. the total internal energy less the electron internal energy), and in the conductivity model. After each conduction step the derived thermodynamic state (pressures, per-material energies, ionization state, :math:`T_e`) is recomputed and exchanged, since conduction changes the conserved energies but not quantities derived from them and the next hydro stage reads those directly.

Discretization and nonlinear solve
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

Let :math:`E(T)` be the energy density of the conducting species at temperature :math:`T` from the equation of state (with :math:`\bar{Z}` evaluated at that temperature), :math:`E^*` its value at the start of the step, and :math:`\mathbf{F} = -\kappa\nabla T` the conductive flux, evaluated with face conductivities equal to the arithmetic mean of the adjacent cell values. The backward-Euler update is the nonlinear residual equation

.. math::

     R(T) = E(T) - E^* + \Delta t\,\nabla\!\cdot\!\mathbf{F}(T) = 0 .

It is solved by Newton's method: each iteration solves :math:`J\,\delta = R` and updates :math:`T \leftarrow T - s\,\delta`, with :math:`s \le 1` chosen by a line search. The Jacobian is analytic. Its diagonal contains the local heat capacity :math:`\partial E/\partial T` from the equation of state (including the change of :math:`\bar{Z}` with temperature), and its flux terms contain both the usual :math:`\kappa` stencil and the response of the face conductivity to the temperature change, :math:`\partial\kappa/\partial T`. The latter is what gives fast convergence for the strongly nonlinear Spitzer conductivity (:math:`\kappa\propto T^{5/2}`). Both temperature derivatives are one-sided finite differences, taken in the direction the temperature has moved since the start of the step, over a step of :math:`10^{-3}T` that is shortened (by up to :math:`4^3`) where :math:`\bar{Z}` changes by more than 10% across it, so that ionization fronts are resolved. The Jacobian is still approximate (:math:`\bar{Z}` responses and face averages are linearized), so Newton converges quickly but not quadratically to the tightest tolerances.

Each linear system is solved with BiCGSTAB preconditioned by geometric multigrid, configured in ``<ionization/linear_solver_params>`` (see the table below). By default (``conduction_linear_forcing``) the relative tolerance of each linear solve is chosen adaptively (inexact Newton, Eisenstat–Walker choice 2: :math:`\eta_k = \gamma\,(|R_k|/|R_{k-1}|)^\alpha`, clipped to ``[conduction_linear_forcing_min, conduction_linear_forcing_max]``), so early Newton iterations are not over-solved.

The line search (``conduction_line_search*``) backtracks the step :math:`s` until the RMS residual decreases sufficiently. Trial temperatures are floored at half the global minimum of the positive start-of-step temperatures (ghost values from boundary conditions included), which keeps them positive. The floor is deliberately below the minimum itself: the unlimited linear prolongation at refinement boundaries does not guarantee a discrete maximum principle, and a cell at the foot of a steep front can legitimately undershoot the start-of-step minimum slightly; a non-finite linear-solve correction is rejected. The solve converges when the RMS of the normalized residual :math:`R/\max(|E|, |E^*|, |\rho c_v T|)` falls below ``conduction_nonlinear_tolerance``. If it fails to converge, the step is restored to its starting state and retried as ``conduction_retry_substep_divisor`` equal substeps, recursively up to ``conduction_retry_max_depth`` levels. If the deepest retry also fails, the run aborts.

Energy is updated *conservatively*: once the temperature has converged, the conserved energy is set to :math:`E^* - \Delta t\,\nabla\!\cdot\!\mathbf{F}(T)` from the converged fluxes, rather than :math:`E(T)` from the equation of state. The two agree to the nonlinear tolerance, but the flux form telescopes exactly, so total energy is conserved to roundoff regardless of the solver tolerances. In a moving fluid only the internal energy of the conducting species is updated; the kinetic energy is not conducted.

Refinement boundaries. At a coarse/fine boundary the coarse-side face flux is replaced by the sum of the fine fluxes (the flux-correction exchange), for the residual and for the final conservative update. The ghost values of the conducting temperature are filled by unlimited linear prolongation (ion conduction works on a copy of the ion temperature, ``ion_conduction_temperature``, so that hydro's bulk temperature keeps its own prolongation), which keeps the fine-side face gradient second-order accurate and the residual differentiable; they are exchanged at the start of every solve (and after every trial) with this prolongation and floored like the trial temperatures, so every residual of a solve uses the same ghost definition. The Newton correction :math:`\delta` is prolongated the same way, so the linearized operator is the exact derivative of the residual at refinement boundaries as well (this prolongation also transfers corrections between multigrid levels). A limited (minmod) prolongation would make the residual non-differentiable there and is a poor fit for an implicit diffusion solve.

Timestep control. With ``timestep_control = relative`` (the default) the next timestep is chosen so that the electron temperature changes by about ``fractional_change_scale`` in relative terms per conduction step, based on the change over the previous step (temperatures below ``T_scale_floor`` are ignored). A step that had to be completed in retry substeps is measured over the whole step, so a retry does not by itself shrink the following timesteps. ``explicit`` instead limits the step to the hydro ``cfl`` times the stability limit of explicit diffusion, :math:`1/(2\chi_e\sum_d \Delta x_d^{-2})` with the electron thermal diffusivity :math:`\chi_e = \kappa_e/(\rho c_{v,e})`. That is much more restrictive than the implicit solve needs, so it is mainly useful for comparisons with explicit schemes. Both act only through electron conduction: ion conduction has no timestep limit of its own and relies on the retry substepping.

Electron heat-flux limiter
^^^^^^^^^^^^^^^^^^^^^^^^^^

In hot, low-density plasma, such as the corona of a laser-heated target, the Spitzer–Härm flux can exceed what the electrons could carry even by free streaming, which signals the breakdown of local (diffusive) transport. Setting ``electron_flux_limiter = true`` (it is off by default) limits the electron flux through each face harmonically,

.. math::

     \mathbf{F} = -\frac{\kappa\,\nabla T_e}{1 + \kappa|\nabla T_e| / (f\,q_{fs})}, \qquad
     q_{fs} = n_e\,k_B T_e \left(\frac{k_B T_e}{m_e}\right)^{1/2},

so it equals the Spitzer–Härm flux where :math:`\kappa|\nabla T_e| \ll f q_{fs}` and approaches :math:`f q_{fs}` where Spitzer–Härm would exceed it. Here :math:`f` is ``electron_flux_limit_fraction`` (default 0.06), :math:`n_e` is formed from the per-material ionization states, and the face value of :math:`q_{fs}` is the mean of the two adjacent cells. The limiter applies to electron conduction only; ion conduction and the ``explicit`` timestep estimate use the unlimited conductivity.

The flux limiter is a phenomenological stand-in for nonlocal electron transport, so its value is not universal. It also depends on how :math:`q_{fs}` is defined and on the form of the limiter: the value above is for this :math:`q_{fs}` (with no additional numerical factor) and this harmonic form, :math:`1/F = 1/F_{SH} + 1/(f q_{fs})`. The harmonic form always gives a smaller flux than a "sharp cutoff" :math:`\min(F_{SH}, f q_{fs})` with the same :math:`f` (half of it where :math:`F_{SH} = f q_{fs}`), and the difference between the two can be significant (Delettrez, *Can. J. Phys.* **64**, 932, 1986). Modeling laser–target experiments with this harmonic form gave :math:`f \approx 0.03` to 0.1 (Malone, McCrory & Morse, *Phys. Rev. Lett.* **34**, 721, 1975), and :math:`f = 0.06` is the standard value of direct-drive implosion modeling, e.g. in the LILAC code (Craxton et al., "Direct-drive inertial confinement fusion: A review," *Phys. Plasmas* **22**, 110501, 2015, which uses the same definition of :math:`q_{fs}` and reviews the experimental evidence for values of 0.03 to 0.06). Other regimes may call for a different value. The limiter is off by default, so that conduction is the local Spitzer–Härm transport unless a problem asks for the limiter; problems such as laser-driven targets, whose hot, low-density regions are outside the validity of local transport, should turn it on.

The limiter is *lagged*: the face factor :math:`1/(1 + \kappa|\nabla T_e|/(f q_{fs}))` is evaluated once per conduction solve, from the start-of-step temperature (at the start of each retry substep too), and held fixed while Newton iterates. Each solve therefore remains a nonlinear diffusion problem for which the analytic Jacobian is exact, and energy is still conserved to roundoff. Evaluating the limiter at the Newton iterate instead makes the saturated flux behave like a nonlinear wave moving at about :math:`f (k_B T_e/m_e)^{1/2}`, and Newton then converges very poorly once that front crosses more than about a cell per step: in a laser-driven capsule problem it took an order of magnitude more Newton iterations, with frequent retries, than the lagged limiter. The price of lagging is a first-order (in time) error in the limited flux, largest where the limiter factor changes quickly, i.e. at moving heat fronts. It is controlled by the timestep: in the same problem, at the timestep of ``fractional_change_scale = 1``, lagging roughly doubled the error in :math:`T_e` (relative to a time-converged solution) compared with evaluating the limiter at the iterate, while a five times smaller timestep made the lagged result more accurate than the iterated one at the larger step, and still cheaper to compute.

Using implicit conduction
^^^^^^^^^^^^^^^^^^^^^^^^^

The defaults are a good starting point. In particular:

* Keep ``conduction_linear_forcing = true`` (the default). The number of Newton iterations is set by the nonlinear tolerance and the Jacobian, not by how accurately each linear system is solved, so a loose, adaptive linear tolerance gives the same converged answer for much less work: on the ``shafranov`` test, about 3x fewer BiCGSTAB iterations than a tight fixed tolerance, with results identical to the nonlinear tolerance.
* ``conduction_nonlinear_tolerance`` (default ``1e-6``) controls how closely the temperature satisfies the implicit equation, i.e. the consistency between :math:`T` and :math:`E(T)`. It does not affect energy conservation, which is to roundoff in any case. Tightening it costs a few Newton iterations per order of magnitude.
* The linear tolerances in ``<ionization/linear_solver_params>`` are absolute unless ``relative_residual = true``. ``residual_tolerance`` is then an absolute bound on the RMS residual of :math:`J\delta = R`, in units of energy density (erg cm\ :math:`^{-3}`); with forcing it acts as an additional (absolute) stopping criterion alongside the adaptive relative one, so it should be small compared with typical energy densities. A solve that reaches ``max_iterations`` stops without an error, and Newton continues from its partial correction.
* Accuracy in time is controlled by the timestep, not by the solver tolerances. Lower ``fractional_change_scale`` for a more accurate conductive front; this also reduces the error of the lagged flux limiter. A relative change of order 1 per step (``fractional_change_scale = 1``) is a large time error.
* The electron flux limiter is off by default. Turn it on (``electron_flux_limiter = true``) where local Spitzer–Härm transport would exceed the free-streaming limit, e.g. in laser-heated coronae; ``electron_flux_limit_fraction = 0.06`` (the default) is the standard value for direct-drive laser modeling.

When solves fail, the step is retried with substeps automatically. Frequent retries (``Retrying failed conduction solve ...`` messages) indicate a step that is too large for the nonlinearity: lower ``fractional_change_scale``, or raise ``conduction_nonlinear_max_iterations`` or ``conduction_retry_max_depth``. Setting ``conduction_print_nonlinear = true`` prints, on rank 0:

* ``Conduction <species> attempt depth = d dt = ...``: start of a solve (``d > 0`` for a retry substep);
* ``Conduction linear forcing eta = ...``: the relative linear tolerance chosen for this Newton iteration;
* ``Conduction Newton initial RMS residual = ...``: the normalized residual at the start of a Newton iteration;
* ``Conduction Newton RMS correction = ...``: the size of the correction :math:`\delta` (``(rejected)`` if it was not finite);
* ``Conduction Newton line search step = s RMS residual = ...``: each line-search trial, marked ``(retry)`` when it backtracks and ``(failed)`` when no acceptable step was found.

``<ionization/linear_solver_params>`` ``print_per_step = true`` additionally prints the residual of every BiCGSTAB iteration.

Debug builds only (when ``NDEBUG`` is not defined), setting ``ionization/conduction_check_jacobian=true`` compares, at the start of every conduction solve, the analytic Jacobian applied to a rough perturbation of the temperature with the finite-difference directional derivative of the residual, prints the relative difference, and warns if it exceeds :math:`10^{-3}` (with an exact Jacobian it is at the finite-difference noise level, about :math:`10^{-5}`). The nonlinear solve then proceeds from the unperturbed state. This is intended for validating the derivatives when adding or modifying a conductivity or equation-of-state model.

Plasma Viscosity
~~~~~~~~~~~~~~~~

Optionally (``plasma_viscosity``), an ion viscous stress :math:`\mathsf{\sigma}_{\text{visc}}` is added to the bulk momentum and total-energy equations of Chapter :ref:`chap:hydro` as a divergence source,

.. math::

     \frac{\partial \left(\rho\vec{v}\right)}{\partial t}
       + \nabla\!\cdot\!\left(\rho\vec{v}\otimes\vec{v}+ p\,\mathsf{I}\right)
       &= \nabla\!\cdot\!\mathsf{\sigma}_{\text{visc}}, \\[2pt]
     \frac{\partial E}{\partial t}
       + \nabla\!\cdot\!\left[\left(E + p\right)\vec{v}\right]
       &= \nabla\!\cdot\!\left(\mathsf{\sigma}_{\text{visc}}\!\cdot\!\vec{v}\right),

so momentum diffuses and the associated viscous dissipation heats the fluid. The stress is Newtonian in the (bulk) strain rate :math:`\mathsf{e}` (Chapter :ref:`chap:strength`),

.. math::

     \mathsf{\sigma}_{\text{visc}} = 2\eta\,\mathsf{e}
       + \left(\eta_b - \tfrac{2}{3}\eta\right)(\nabla\!\cdot\!\vec{v})\,\mathsf{I},

with :math:`\eta` the shear viscosity and :math:`\eta_b` the bulk viscosity. The shear viscosity is set by ``ion_viscosity_model``: either a user-supplied constant (``ion_shear_viscosity``, ``ion_bulk_viscosity``), or the Fokker–Planck–Landau plasma model (Arnault, *High Energy Density Phys.* **9**, 711, 2013; Vold et al., *Phys. Plasmas* **24**, 042702, 2017),

.. math::

     \eta = \sum_i \frac{\alpha_{ij}\,n_i\,k_B T_i}{\sum_j \nu_{ij}},

where the ion–ion momentum-exchange rates :math:`\nu_{ij}` are summed over the ion species in the cell, :math:`n_i` is the ion number density, and :math:`T_i` the ion temperature. This is a bulk (whole-cell) transport coefficient built from the per-material ion states, in the same spirit as the conductivities above.

Input Parameters
----------------

Ionization is enabled with the ``ionization`` toggle in the ``<physics>`` block (Section :ref:`sec:physics-block`). When it is on, every material must provide an ``electron_eos`` block (Chapter :ref:`chap:materials`). The remaining controls live in the ``<ionization>`` block.

.. list-table:: Parameters in the ``<ionization>`` block.
   :class: wraptable
   :header-rows: 1
   :widths: 25 12 18 45

   * - Parameter
     - Type
     - Default
     - Description
   * - fully_ionized
     - bool
     - ``false``
     - Force :math:`\bar{Z} = Z_{\text{nuc}}` (fully ionized).
   * - root_tol
     - Real
     - ``1e-8``
     - Root-find tolerance for the electron temperature. A failed root find falls back to the ion temperature; failures are counted and reported once per timestep.
   * - advect_electron_entropy
     - bool
     - ``false``
     - Advect electron entropy density instead of solving the electron energy with a :math:`p\,\mathrm{d}V` source.
   * - electron_ion_coupling
     - bool
     - ``false``
     - Relax :math:`T_e` and :math:`T_i` toward equilibrium.
   * - electron_ion_coupling_model
     - string
     - ``landau_spitzer``
     - Coupling model: ``constant`` or ``landau_spitzer``.
   * - tau_ei
     - Real
     - ``0.0``
     - Constant coupling time (used when model is ``constant``).
   * - coulomb_logarithm
     - string
     - ``brysk``
     - :math:`\ln\Lambda` model: ``basic``, ``brysk``, ``lee_moore``, or ``bps``.
   * - electron_thermal_conduction
     - bool
     - ``false``
     - Solve electron heat conduction.
   * - electron_conductivity_model
     - string
     - ``spitzer_volume_average_arithmetic``
     - Electron conductivity model: ``spitzer_volume_average_arithmetic``, ``spitzer_volume_average_harmonic``, ``spitzer_electron_number_density_average`` (Spitzer–Härm per material, combined as described above), or ``constant``.
   * - electron_conductivity
     - Real
     - ``0.0``
     - Constant electron conductivity (if selected).
   * - electron_flux_limiter
     - bool
     - ``false``
     - Limit the electron heat flux to ``electron_flux_limit_fraction`` times the free-streaming flux (harmonic, lagged; see *Electron heat-flux limiter*).
   * - electron_flux_limit_fraction
     - Real
     - ``0.06``
     - Flux-limiter fraction :math:`f` (must be positive).
   * - ion_thermal_conduction
     - bool
     - ``false``
     - Solve ion heat conduction.
   * - ion_conductivity_model
     - string
     - ``braginskii``
     - Ion conductivity model: ``braginskii`` or ``constant``.
   * - ion_conductivity
     - Real
     - ``0.0``
     - Constant ion conductivity (if selected).
   * - plasma_viscosity
     - bool
     - ``false``
     - Add the ion viscous stress to the momentum and energy equations.
   * - ion_viscosity_model
     - string
     - ``fokker_planck_landau``
     - Viscosity model: ``fokker_planck_landau`` or ``constant``.
   * - ion_shear_viscosity
     - Real
     - ``1.0``
     - Constant shear viscosity :math:`\eta` (if model is ``constant``).
   * - ion_bulk_viscosity
     - Real
     - ``0.0``
     - Constant bulk viscosity :math:`\eta_b` (if model is ``constant``).
   * - timestep_control
     - string
     - ``relative``
     - Conduction timestep control (electron conduction only): ``relative`` or ``explicit``.
   * - T_scale_floor
     - Real
     - ``1.0``
     - Temperature-scale floor for ``relative`` step control.
   * - fractional_change_scale
     - Real
     - ``0.1``
     - Target relative :math:`T_e` change per conduction step (``relative`` control).
   * - conduction_nonlinear_max_iterations
     - int
     - ``50``
     - Maximum Newton iterations per conduction solve.
   * - conduction_nonlinear_tolerance
     - Real
     - ``1e-6``
     - RMS relative-residual tolerance for the nonlinear solve.
   * - conduction_print_nonlinear
     - bool
     - ``false``
     - Print Newton convergence information.
   * - conduction_linear_forcing
     - bool
     - ``true``
     - Choose the relative linear-solve tolerance of each Newton step adaptively (inexact Newton). The absolute ``residual_tolerance`` of ``linear_solver_params`` still applies.
   * - conduction_linear_forcing_min, conduction_linear_forcing_max
     - Real
     - ``1e-4``, ``1e-2``
     - Smallest and largest relative linear tolerance chosen by the forcing (the maximum is also used on the first step).
   * - conduction_linear_forcing_gamma, conduction_linear_forcing_exponent
     - Real
     - ``0.9``, ``2.0``
     - Eisenstat–Walker parameters :math:`\gamma,\alpha` in :math:`\eta_k = \gamma\,(|R_k|/|R_{k-1}|)^\alpha`.
   * - conduction_line_search
     - bool
     - ``true``
     - Backtrack Newton steps on the residual norm.
   * - conduction_line_search_max_backtracks
     - int
     - ``30``
     - Maximum number of backtracking reductions.
   * - conduction_line_search_contraction
     - Real
     - ``0.5``
     - Step contraction factor per backtrack.
   * - conduction_line_search_sufficient_decrease
     - Real
     - ``1e-4``
     - Required fractional decrease of the residual norm.
   * - conduction_line_search_min_step
     - Real
     - ``1/64``
     - Smallest damping factor accepted.
   * - conduction_retry_substep_divisor
     - int
     - ``2``
     - Number of equal substeps used to retry a failed solve (at least 2).
   * - conduction_retry_max_depth
     - int
     - ``4``
     - Maximum recursion depth of failed-solve retries; the run aborts if the deepest retry fails.
   * - conduction_check_jacobian
     - bool
     - ``false``
     - Debug builds only: check the analytic Jacobian against finite differences (see above).
   * - zbar_floor
     - Real
     - ``1e-6``
     - Floor on :math:`\bar{Z}` in microphysics evaluations.
   * - ion_number_density_floor
     - Real
     - ``1e11``
     - Floor on ion number density (cm\ :math:`^{-3}`).

The Newton linear solves are configured in the ``<ionization/linear_solver_params>`` block, parsed by Parthenon's BiCGSTAB and multigrid solvers. The most useful parameters:

.. list-table:: Parameters in the ``<ionization/linear_solver_params>`` block.
   :class: wraptable
   :header-rows: 1
   :widths: 25 12 18 45

   * - Parameter
     - Type
     - Default
     - Description
   * - residual_tolerance
     - Real
     - ``1e-12``
     - Stopping tolerance on the RMS residual. Absolute (energy density, erg cm\ :math:`^{-3}`) unless ``relative_residual = true``, in which case it is relative to the RMS right-hand side. With ``conduction_linear_forcing`` it is the absolute criterion and the relative one is set by the forcing.
   * - relative_residual
     - bool
     - ``false``
     - Interpret ``residual_tolerance`` as relative to the right-hand side.
   * - max_iterations
     - int
     - ``1000``
     - Maximum BiCGSTAB iterations per linear solve. Reaching it ends the solve without an error.
   * - precondition
     - bool
     - ``true``
     - Use a preconditioner (``preconditioner``, default ``Multigrid``).
   * - smoother
     - string
     - ``SRJ2``
     - Multigrid smoother: ``SRJ1``, ``SRJ2``, or ``SRJ3``.
   * - max_coarsenings
     - int
     - unlimited
     - Maximum number of levels in the multigrid hierarchy.
   * - print_per_step
     - bool
     - ``false``
     - Print the residual of every BiCGSTAB iteration.

Registered Fields
-----------------

The ionization package registers the bulk electron fields in the table below, and (through the materials package) the per-material :math:`\bar{Z}` and electron-energy fields. The transported electron quantity is either ``electron_internal_energy`` (the default) or, when ``advect_electron_entropy`` is set, ``electron_entropy``; the remaining bulk electron fields are derived. The implicit conduction solve additionally allocates operator-split auxiliary fields (diffusion coefficients and their temperature responses, Newton residuals and iterates, temperature deltas) that are internal to the solver and omitted here.

.. list-table:: Principal fields registered by the ionization package.
   :class: wraptable
   :header-rows: 1
   :widths: 30 14 16 40
   :name: tab:ionization-fields

   * - Field
     - Symbol
     - Components
     - Metadata / description
   * - ccbulk::electron_internal_energy
     - :math:`u_e`
     - 1
     - Cell, Independent, Intensive, FillGhost, WithFluxes; electron energy density (default transported quantity; its flux is built from the per-material face states, so it is not flagged Advected).
   * - ccbulk::electron_entropy
     - :math:`s_e`
     - 1
     - Cell, Independent, Intensive, FillGhost, Advected, WithFluxes, Conserved; electron entropy density (when ``advect_electron_entropy``).
   * - ccbulk::electron_temperature
     - :math:`T_e`
     - 1
     - Cell, Intensive, Derived, OneCopy, FillGhost; electron temperature.
   * - ccbulk::electron_pressure
     - :math:`p_e`
     - 1
     - Cell, Intensive, Derived, OneCopy; electron pressure.
   * - ccbulk::electron_number_density
     - :math:`n_e`
     - 1
     - Cell, Intensive, Derived, OneCopy; free-electron number density.
   * - ccbulk::electron_bulk_modulus
     - :math:`B_e`
     - 1
     - Cell, Intensive, Derived, OneCopy; electron bulk modulus.
   * - ccbulk::electron_gruneisen_parameter
     - :math:`\Gamma_e`
     - 1
     - Cell, Intensive, Derived, OneCopy; electron Grüneisen parameter.
   * - ccbulk::ion_shear_viscosity
     - :math:`\eta`
     - 1
     - Cell, Intensive, Derived, OneCopy; ion shear viscosity (when ``plasma_viscosity``).
   * - cm::ionization_zbar
     - :math:`\bar{Z}`
     - 1
     - Cell, Sparse, Derived, OneCopy, FillGhost; per-material mean ionization state.

Example
-------

A single ionized material with electron–ion coupling and electron conduction:

.. code:: python

   riot.input("physics", ionization=True)
   riot.input("ionization",
              electron_ion_coupling=True,
              electron_ion_coupling_model="landau_spitzer",
              coulomb_logarithm="brysk",
              electron_thermal_conduction=True)
   riot.input("material0", label="plasma",
              eos_type="IdealGas", Gamma=1.66667, Cv=1.0e12,
              electron_eos="plasma_electrons")
   riot.input("plasma_electrons", eos_type="IdealElectrons")
