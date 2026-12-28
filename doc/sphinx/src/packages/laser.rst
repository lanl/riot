.. _`chap:laser`:

Laser Ray Tracing
=================

The ``lasers`` package models laser energy deposition by
geometric-optics ray tracing. Each laser beam is discretized into many
sample rays that are launched at the domain boundary, refracted
through the plasma by the electron-density gradient, and attenuated by
inverse-bremsstrahlung absorption; the absorbed energy is deposited
into the electron internal energy. Because the absorption and
refraction depend on the electron density, temperature, and mean
ionization, the package *requires the ionization package*
(Chapter :ref:`chap:ionization`) to be active.

.. note::

   The package supports Cartesian meshes (1D, 2D, or 3D) and 2D
   (:math:`r`–:math:`z`) cylindrical meshes; 3D cylindrical and other
   coordinate systems are not supported.

Governing Equations
-------------------

Beams and Rays
~~~~~~~~~~~~~~

A *beam* is defined by a lens position and a target position (which
set its centerline and focusing), a wavelength, a transverse power
profile, and a power-versus-time history. Each beam is sampled into
many *rays* on an equal-area polar grid over its spot, each ray
carrying a fraction of the beam power set by the profile weight. Rays
are tracked as Lagrangian particles (Parthenon swarm particles) that
carry a position, velocity, time, energy (current and initial),
wavelength, and the transport state described below, and are
communicated between mesh blocks and MPI ranks as they cross the
domain.

Ray Transport
~~~~~~~~~~~~~

Each ray follows the geometric-optics trajectory of a medium with refractive index

.. math::

   n_r = \sqrt{1 - n_e/n_c},

where :math:`n_e` is the electron number density and :math:`n_c` is
the critical density for the ray wavelength :math:`\lambda`,

.. math::

     n_c(\lambda) = \frac{\pi\,m_e\,c^2}{\lambda^2 q_e^2}.

A ray is in one of two transport modes, chosen cell by cell:

*Refracting.* In a cell with :math:`n_e \ge f_r\,n_c` and
:math:`T_e \ge T_r` (``refraction_density_fraction``,
``refraction_temperature_cutoff``) the ray bends toward lower density
under an acceleration proportional to the gradient of the
node-interpolated electron density,

.. math::

     \frac{\mathrm{d}\vec{v}}{\mathrm{d}s}
       = -\,\frac{\lambda^2 q_e^2}{2\pi\,m_e}\,\nabla n_e ,

and travels at the local group speed :math:`c\,\sqrt{1 -
n_e/n_c}`. The trajectory is integrated cell by cell with a
velocity–Verlet push that steps to the next cell face (in several
shorter steps where the acceleration is large).

*Ballistic.* Everywhere else (low density or cold plasma, where
refraction is negligible) the ray travels in a straight line at the
speed it had on entering the mode.

When a ray crosses into a cell of the other mode, Snell's law is
applied at the cell face with the density gradient as the interface
normal, so the ray's tangential wave vector is preserved. If that does
not send the ray into the new cell, the refraction is repeated with the
face normal. If that also fails the ray is reflected and stays in its
original cell and mode. A ray that reaches the critical density
(:math:`n_e \ge n_c`) is carried along the density gradient to the
first supercritical cell, where it deposits its remaining energy;
otherwise the density gradient alone turns rays back.

Inverse-Bremsstrahlung Absorption
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Along its path a ray is absorbed by electron–ion collisions. The absorption coefficient is

.. math::

     \kappa \;\propto\; \frac{n_e^2\,\bar{Z}\,\ln\Lambda}{n_c\,T_e^{3/2}\,
                             \sqrt{1 - n_e/n_c}} ,

where :math:`\bar Z` is the mean ionization state, :math:`T_e` the
electron temperature, and :math:`\ln\Lambda` the Coulomb logarithm
(fixed at :math:`7`). Over a path length :math:`\Delta s` through a
cell the optical depth is :math:`\tau = \kappa\,\Delta s` and the ray
loses the fraction

.. math::

     \Delta\mathcal{E} = \mathcal{E}\left(1 - e^{-\tau}\right)

of its energy, where the electron temperature in :math:`\kappa` is
allowed to rise as the ray heats the cell. With :math:`r =
\mathcal{E}/(C_e V T_e)` the relative temperature rise the ray would
cause (:math:`C_e` the electron heat capacity, :math:`V` the cell
volume), the absorbed fraction :math:`f` solves

.. math::

     f = 1 - \exp\!\left[-\tau\,(1 + r f)^{-3/2}\right].

The equation is solved by a safeguarded Newton iteration, or, when
:math:`r \le 10^{-4}`, in closed form to first order in :math:`r`,
:math:`f = (1 - e^{-\tau}) / (1 + \tfrac{3}{2} r \tau e^{-\tau})`,
whose relative error is below :math:`2\times10^{-9}`. The absorbed energy
is deposited into the cell. It is accumulated as a deposition *rate*
(``ccbulk::laser_deposition``) and, at the end of the step, integrated
into the electron internal energy
:math:`u_e` and the bulk total energy :math:`E`,

.. math::

     u_e \mathrel{+}= \Delta t\,\dot{q}_{\text{laser}}, \qquad
     E   \mathrel{+}= \Delta t\,\dot{q}_{\text{laser}} .

Setting ``enable_deposition`` ``= false`` traces the rays but
suppresses the energy deposition (useful for visualizing beam paths).

Power History
~~~~~~~~~~~~~

Each beam’s ``power_watts``-versus-``time_ns`` table is converted to
CGS and treated as piecewise linear in time; its cumulative energy is
integrated exactly. The energy released over a step is the difference
of the cumulative energy at the ends of the step, and it is distributed
among the beam’s rays by their profile weights, which are normalized
so the whole beam power is captured.

Numerical Method
----------------

The laser update runs at the top of each cycle, before the
hydrodynamic step. It interpolates the electron density to mesh nodes,
spawns rays on the boundary blocks where each beam enters the domain,
and then traces every ray to completion: rays are pushed cell by cell,
depositing energy as they go, and those that cross a block or rank
boundary are handed to Parthenon’s swarm communication and continued
on the next iteration until no rays remain active. Ray tracing uses a
*fast-light* approximation — each ray crosses the whole mesh within a
single cycle, so there is no finite ray transit time.

A ray is removed when it leaves the mesh, when it has deposited all of
its energy at the critical surface, or when its energy falls to zero.
It is also removed, without depositing what is left, when its energy
drops below ``min_energy_fraction`` of its initial energy or below
``min_energy``. Absorption only ever scales the energy of a ray down, so
without this a ray that is trapped, in a cavity for example, is traced
for thousands of passes after its energy has become negligible. A ray that has been through
``max_ray_passes`` passes, or that takes 100000 steps in one pass, is
removed as well, with a message that gives its position, velocity, energy
and transport mode. It is stuck, most likely in a region that it cannot
get out of.

After the trace, the package votes on the time step. The absorption of
each ray already accounts for the heating of the electrons in the cell
it is crossing (see above), so there is no separate limit on how far
the electron energy may change; when the fluid is evolving, the vote
only keeps the heating from violating the subsequent hydrodynamic CFL
condition. The estimate is scaled by ``dt_safety``. If the vote lowers the time
step, the rays are traced again with the smaller step (up to 16 times,
after which the run stops). Every retry costs a full trace, so a warning
is printed each time it happens; a run that prints it often is spending
much of its time retracing and may do better with a smaller initial
time step. When the fluid is held fixed
(``fixed_fluid``), the laser deposition is the entire step.

The history output ``laser_max_sweep_passes`` is the largest number of
passes (rounds of tracing and communicating rays) any sweep needed
since the last history output. A healthy sweep takes tens to a few
hundred; a count that approaches the limit of 100000 means rays are
not leaving the domain or being absorbed.

Input Parameters
----------------

Lasers are enabled with ``lasers`` ``= true`` in the ``<physics>``
block (Section :ref:`sec:physics-block`); ``ionization`` must also be
enabled, and electron entropy advection
(``advect_electron_entropy`` in ``<ionization>``) is not supported. Global controls live in the ``<laser>`` block; each beam is
defined in its own contiguous, zero-based ``<laser0>``, ``<laser1>``,
… block.

.. list-table:: Global parameters in the ``<laser>`` block.
   :class: wraptable
   :header-rows: 1
   :widths: 25 12 18 45

   * - Parameter
     - Type
     - Default
     - Description
   * - enable_deposition
     - bool
     - ``true``
     - Deposit absorbed energy; ``false`` traces rays without heating.
   * - node_interp_order
     - int
     - ``2``
     - Order of the cell-to-node electron-density interpolation (:math:`2` or :math:`4`).
   * - refraction_density_fraction
     - Real
     - ``0.1``
     - Rays refract only where :math:`n_e/n_c` is at least this; must be in :math:`[0, 1)`.
   * - refraction_temperature_cutoff
     - Real
     - ``3000``
     - Rays refract only where the electron temperature (K) is at least this.
   * - dt_safety
     - Real
     - ``0.95``
     - Safety factor on the laser-limited time step.
   * - min_energy_fraction
     - Real
     - ``1e-10``
     - A ray whose energy falls below this fraction of its initial energy is no longer
       traced and is removed. Its remaining energy is not deposited. Must be in
       :math:`[0, 1)`; ``0`` removes a ray only when it has no energy left. Absorption
       never brings a ray's energy to exactly zero, so a ray that is trapped, in a
       cavity for example, is otherwise traced for thousands of passes after its
       energy has become negligible.
   * - max_ray_passes
     - int
     - ``2000``
     - A ray that has been through this many passes (rounds of tracing and communicating
       rays) is removed, with a message that gives its state. It bounds the length of a
       sweep, so that a ray that cannot leave a region does not hold the run up. A sweep
       of a healthy problem takes tens to a few hundred passes. Must be at least 1 and
       less than 100000, the limit of the passes of a sweep.
   * - min_energy
     - Real
     - ``0.0``
     - A ray whose energy (erg) falls below this value is no longer traced and is
       removed. Its remaining energy is not deposited. Must not be negative. It can be
       used together with ``min_energy_fraction``; a ray is removed when it meets either.

Each ``<laser>``\ :math:`N` block defines one beam. A beam may instead
point to a separate input file with ``laser_file`` (read under the
block named by ``name``, defaulting to ``laser``\ :math:`N`), which is
convenient for reusing a beam definition across problems.

.. list-table:: Per-beam parameters in each ``<laser``\ :math:`N`\ ``>`` block.
   :class: wraptable
   :header-rows: 1
   :widths: 25 12 18 45

   * - Parameter
     - Type
     - Default
     - Description
   * - laser_file
     - string
     - —
     - Optional separate file holding this beam’s parameters.
   * - name
     - string
     - ``laser``\ :math:`N`
     - Block name to read within ``laser_file``.
   * - time_ns
     - list
     - —
     - Times (ns) of the power history; required, :math:`\ge 2` entries.
   * - power_watts
     - list
     - —
     - Beam power (W) at each ``time_ns``; same length.
   * - wavelength_nm
     - Real
     - ``351.0``
     - Laser wavelength (nm).
   * - lens_x
     - list
     - —
     - Lens center position :math:`(x,y,z)`; required.
   * - target_x
     - list
     - —
     - Target/focus center position :math:`(x,y,z)`; required.
   * - target_size_ratio
     - Real
     - —
     - Target spot size relative to the lens spot (sets convergence).
   * - phi
     - Real
     - —
     - Roll angle (rad) of the beam’s transverse axes about the centerline.
   * - phi_axis
     - string
     - —
     - Reference axis for ``phi``: ``x``, ``y``, or ``z``.
   * - distribution
     - string
     - —
     - Transverse power profile: ``flat`` or ``super`` (super-Gaussian).
   * - power_semi_major_axis
     - Real
     - —
     - Spot semi-major axis.
   * - power_semi_minor_axis
     - Real
     - —
     - Spot semi-minor axis.
   * - power_super_exp
     - Real
     - —
     - Super-Gaussian order (required when ``distribution`` ``= super``).
   * - power_sample_frac
     - Real
     - ``0.999``
     - Fraction of beam power the sampled super-Gaussian spot must capture.
   * - grid_type
     - string
     - —
     - Ray sampling grid; ``equal_area``.
   * - nr
     - int
     - —
     - Number of radial rings in the sample grid.
   * - ntarget
     - int
     - —
     - Target total number of sample rays.

Registered Fields
-----------------

The package registers the diagnostic and coupling fields in the table
below (all single-copy), plus the node-centered electron density used
by the ray push and a swarm of ray particles. The deposited energy is
carried by ``ccbulk::laser_deposition`` (a rate), integrated into the
electron and total energy each step.

.. list-table:: Fields registered by the laser package.
   :class: wraptable
   :header-rows: 1
   :widths: 30 14 16 40
   :name: tab:laser-fields

   * - Field
     - Symbol
     - Components
     - Metadata / description
   * - ccbulk::laser_deposition
     - :math:`\dot{q}_{\text{laser}}`
     - 1
     - Cell, OneCopy; laser energy deposition rate.
   * - ccbulk::laser_energy_density
     - —
     - 1
     - Cell, OneCopy; path-averaged in-cell laser energy density (diagnostic).
   * - ccbulk::laser_tau_max
     - :math:`\tau_{\max}`
     - 1
     - Cell, OneCopy; maximum per-cell optical depth (drives the time step).
   * - ccbulk::laser_electron_heat_capacity
     - :math:`C_e`
     - 1
     - Cell, OneCopy; electron heat capacity per volume, for the heating-limited absorption.
   * - nv::electron_number_density
     - :math:`n_e`
     - 1
     - Node, Derived, OneCopy, FillGhost; node-interpolated electron density for the ray
       push, with prolongation and restriction across refinement levels.
   * - particles::laser
     - —
     - —
     - Swarm of ray particles carrying position, velocity, time, current and initial
       energy, wavelength, and transport state.

Example
-------

A single flat-profile beam entering from the :math:`-x` boundary and focused along the :math:`x` axis, delivering :math:`2\,\mathrm{kJ}` over :math:`1\,\mathrm{ns}` into an ionized plasma:

.. code:: python

   riot.input("physics", hydro=True, ionization=True, lasers=True)

   riot.input("laser", enable_deposition=True, dt_safety=0.7)

   riot.input("laser0",
              lens_x=[-1.0, 0.0, 0.0],       # beam origin
              target_x=[ 1.0, 0.0, 0.0],     # focus (defines pointing)
              target_size_ratio=1.0,
              phi=0.0, phi_axis="z",
              distribution="flat",
              power_semi_major_axis=0.01,    # spot half-widths
              power_semi_minor_axis=0.01,
              grid_type="equal_area", nr=1, ntarget=10,
              time_ns=[0.0, 1.0],            # power history
              power_watts=[2.0e12, 2.0e12],  # 2 kJ / 1 ns
              wavelength_nm=530.0)
