.. _`chap:self-gravity`:

Self-Gravity
============

The ``self_gravity`` package adds the gravitational field of the fluid itself to the hydrodynamics of Chapter :ref:`chap:hydro`. In each integrator stage it computes the potential :math:`\phi` of the current mass distribution and sources the bulk momentum and total energy with the resulting force. It is independent of the constant-acceleration ``gravity`` package of Chapter :ref:`chap:gravity`, and requires hydrodynamics to be enabled.

Governing Equations
-------------------

The potential solves Poisson's equation,

.. math::

     \nabla^2\phi = 4\pi G\,\rho_\mathrm{grav},
     \qquad
     \rho_\mathrm{grav} = \sum_{m \ne m_\mathrm{inert}} \max(\rho_m, 0),

where the sum runs over the material densities :math:`\rho_m`, excluding an optional *inert* material :math:`m_\mathrm{inert}` (see ``inert_matid`` below). The fluid feels the force :math:`-\rho\nabla\phi` and does work against it,

.. math::

     \frac{\partial \left(\rho\vec{v}\right)}{\partial t} + \dots
       = -\sum_{m \ne m_\mathrm{inert}} \rho_m \nabla\phi, \qquad
     \frac{\partial E}{\partial t} + \dots
       = -\sum_{m \ne m_\mathrm{inert}} \vec{F}_{\rho_m}\!\cdot\nabla\phi,

with :math:`\vec{F}_{\rho_m}` the mass flux of material :math:`m`. The inert material neither sources nor feels gravity; it is meant for a background that stands in for vacuum and should stay static at uniform pressure.

Discretization
--------------

The momentum source uses the cell density times the centered difference of :math:`\phi`. The energy source is written with the corrected face mass fluxes of the current stage rather than with :math:`\rho\vec{v}`: on each face, the mass flux times the potential difference across the face is split equally between the two neighboring cells,

.. math::

     \dot E_i = -\frac{1}{2\Delta x}\left[F_{i-1/2}\left(\phi_i - \phi_{i-1}\right)
       + F_{i+1/2}\left(\phi_{i+1} - \phi_i\right)\right],

summed over materials and directions. Because these are the same fluxes that move the mass, the gravitational work matches the change of potential energy implied by the discrete mass transport, which makes total energy (including the potential energy) consistent.

The source kernel is shared by all solvers; it only reads :math:`\phi`, including the first ghost layer, so every solver must fill the ghost cells.

Solvers
-------

The potential is computed by a *solver* object chosen with ``type``. Solvers derive from the abstract class ``SelfGravity::GravitySolver`` (``src/self_gravity/gravity_solver.hpp``) and are created by ``SelfGravity::MakeSolver``. The available solvers and the parameters each reads from the ``<self_gravity>`` block are listed in the table below; all solvers additionally use the package parameters ``units_override``, ``four_pi_G`` and ``inert_matid``. Defaults and descriptions are in Section :ref:`sec:self-gravity-parameters`.

.. list-table:: Self-gravity solvers.
   :class: wraptable
   :header-rows: 1
   :widths: 25 45 50

   * - ``type``
     - Method
     - Solver parameters
   * - ``multipole``
     - Multipole expansion about a center; monopole (``lmax = 0``) only, mesh must be 3D
     - ``lmax``, ``center``, ``center_x1``, ``center_x2``, ``center_x3`` (only for ``center = fixed``), ``nrbin``, ``rmax``

Multipole (monopole)
~~~~~~~~~~~~~~~~~~~~

``type = multipole`` expands the potential about a center :math:`\vec{x}_0`. Only the monopole, ``lmax = 0``, is implemented: the mass is treated as spherically symmetric about :math:`\vec{x}_0`. Per stage the solver

#. updates the center, if ``center = com``: the total mass and its first moments are reduced over all materials except the inert one, and :math:`\vec{x}_0` is their ratio;
#. bins the cell masses :math:`\rho_\mathrm{grav}\,\Delta V` by the distance of the cell center from :math:`\vec{x}_0` into ``nrbin`` shells of width :math:`\Delta r = r_\mathrm{max}/N_r`; mass beyond :math:`r_\mathrm{max}` is added to the last shell, so the total mass is kept;
#. sums the shell masses over all MPI ranks and builds the tables of the enclosed mass :math:`M(<r_s)` and of :math:`\phi(r_s)` on the shell edges :math:`r_s = s\,\Delta r`, integrating inward from :math:`\phi(r_\mathrm{max}) = -GM/r_\mathrm{max}` with each shell taken as uniform;
#. fills :math:`\phi` in every cell, ghosts included, by linear interpolation in the table, and with :math:`-GM/r` beyond :math:`r_\mathrm{max}`.

The acceleration is taken from :math:`\nabla\phi` in the shared source kernel, not from :math:`GM(<r)/r^2`, so all solvers use the same coupling. The monopole is exact only for spherically symmetric mass distributions and is meant for problems close to that, such as a single star or a collapsing cloud.

Placement in the Time Step
--------------------------

In each integrator stage, the driver first adds one task region in which every mesh partition runs the solver's tasks; the stage's hydrodynamics region follows. Region order guarantees that :math:`\phi` is complete on every partition and rank before any source reads it. The source task runs after the flux correction, since it needs the corrected mass fluxes, and before the stage update, which adds it to the momentum and energy through the package's ``dudt`` subset.

The potential ``grav.phi`` is flagged ``OperatorSplit``, so it is not part of the Runge-Kutta registers and lives only in the ``base`` container. Since it is only computed inside a step, an output written at :math:`t = 0` shows :math:`\phi = 0`.

.. _`sec:self-gravity-parameters`:

Input Parameters
----------------

Self-gravity is enabled with the ``self_gravity`` toggle in the ``<physics>`` block (Section :ref:`sec:physics-block`); ``hydro`` must also be enabled. Enabling it turns off ``sparse_physics``, since the potential needs every block. The package and its solver are configured in the ``<self_gravity>`` block.

.. list-table:: Parameters in the ``<self_gravity>`` block.
   :class: wraptable
   :header-rows: 1
   :widths: 25 12 18 45

   * - Parameter
     - Type
     - Default
     - Description
   * - type
     - string
     - (required)
     - Solver; ``multipole`` is the only choice so far.
   * - units_override
     - bool
     - ``false``
     - Replace the CGS gravitational constant term (``four_pi_G``).
   * - four_pi_G
     - Real
     - ``1.0``
     - :math:`4\pi G` in code units; only read if ``units_override = true``.
   * - inert_matid
     - int
     - ``-1``
     - Material that neither sources nor feels gravity; ``-1`` for none.
   * - lmax
     - int
     - ``0``
     - Multipole order; only ``0`` (monopole) is implemented.
   * - center
     - string
     - ``com``
     - Expansion center: ``com`` (center of mass, updated every stage), ``origin``, or ``fixed``.
   * - center_x1, center_x2, center_x3
     - Real
     - (required for ``fixed``)
     - Expansion center for ``center = fixed``.
   * - nrbin
     - int
     - ``4 * nx1 + 1``
     - Number of radial shells, from the base grid ``nx1``; the ``+ 1`` keeps the cell centers of a centered cube off the shell edges, where round-off in the center would move their mass between shells.
   * - rmax
     - Real
     - see text
     - Outer radius of the shells, must be positive; the default is the distance from the initial expansion center (the origin for ``com``) to the farthest domain corner.

Restrictions
~~~~~~~~~~~~

- Uniform Cartesian coordinates and a 3D mesh only.
- With ``center = com`` the default ``rmax`` is measured from the origin. If the center of mass moves far from it, set ``rmax`` so that it covers the mass; cells beyond it are still handled, their mass is added to the last bin and they see a point-mass potential.
- With ``center = com`` every stage performs extra reductions for the center of mass. They reuse the per-material reductions of the ``masses`` diagnostic (``src/diagnostics/masses.cpp``), which do not need that diagnostic to be enabled.

Outputs
-------

The potential is the cell field ``grav.phi``; add it to the ``variables`` of an output block to write it. The ``masses`` diagnostic (Chapter :ref:`chap:diagnostics`) writes the history column ``material_mass_moments``, the first mass moments :math:`\sum \rho_m x_d\,\Delta V` of each material, next to ``material_mass_sums``; dividing the two gives each material's center of mass.

Example
-------

A self-gravitating gas in units with :math:`G = 1`, expanded about its center of mass:

.. code:: python

   import numpy as np

   riot.input("physics", hydro=True, self_gravity=True)
   riot.input(
       "self_gravity",
       type="multipole",
       units_override=True,
       four_pi_G=4.0 * np.pi,
       center="com",
   )

A complete input is ``inputs/self_gravity/sphere.py``.
