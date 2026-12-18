.. _`chap:gravity`:

Gravity
=======

The ``gravity`` package adds a uniform gravitational acceleration to the hydrodynamics of Chapter :ref:`chap:hydro`.

Governing Equations
-------------------

Gravity enters through a gravitational potential :math:`\Phi`, which exerts an acceleration :math:`\vec{g} = -\nabla\Phi` on the fluid. This acceleration appears as a source on the right-hand sides of the bulk momentum and total-energy equations of Chapter :ref:`chap:hydro`,

.. math::

     \frac{\partial \left(\rho\vec{v}\right)}{\partial t}
       + \nabla\!\cdot\!\left(\rho\vec{v}\otimes\vec{v}+ p\,\mathsf{I} - \mathsf{s}\right)
       &= -\,\rho\,\nabla\Phi, \\[2pt]
     \frac{\partial E}{\partial t}
       + \nabla\!\cdot\!\left[\left(E + p\right)\vec{v}- \mathsf{s}\!\cdot\!\vec{v}\right]
       &= -\,\rho\,\vec{v}\!\cdot\!\nabla\Phi,

where :math:`\rho` is the bulk density and :math:`\vec{v}` the common cell velocity. The momentum source is the body force per unit volume, :math:`-\rho\nabla\Phi`, and the energy source is the rate at which that force does work on the fluid, :math:`-\rho\,\vec{v}\!\cdot\!\nabla\Phi`. RIOT assigns each material its share of this work using its partial density :math:`\bar\rho_m`,

.. math::

     S_{E_m} = -\bar\rho_m\,\vec{v}\!\cdot\!\nabla\Phi.

For a signed acceleration :math:`g` along the mesh axis :math:`\hat{\vec{e}}_d`, the potential is :math:`\Phi = -g\,x_d` so that

.. math::

     \vec{g} = -\nabla\Phi = g\,\hat{\vec{e}}_d ,

and the sources above reduce to :math:`\rho\,g` on the :math:`d`-component of the momentum and :math:`\rho\,v_d\,g` on the energy. The acceleration magnitude and direction are set by ``gravity_g`` and ``gravity_dim``, respectively.

Input Parameters
----------------

Gravity is enabled with the ``gravity`` toggle in the ``<physics>`` block (Section :ref:`sec:physics-block`); ``hydro`` must also be enabled. The acceleration is configured in the ``<gravity>`` block.

.. list-table:: Parameters in the ``<gravity>`` block.
   :class: wraptable
   :header-rows: 1
   :widths: 25 12 18 45

   * - Parameter
     - Type
     - Default
     - Description
   * - gravity_dim
     - int
     - ``2``
     - Axis along which gravity acts (:math:`0=x`, :math:`1=y`, :math:`2=z`).
   * - gravity_g
     - Real
     - ``-9.7998e2``
     - Signed gravitational acceleration :math:`g` (cm/s\ :math:`^2`).

Example
-------

A uniform downward gravitational acceleration along the :math:`y` axis:

.. code:: python

   riot.input("physics", hydro=True, gravity=True)
   riot.input("gravity", gravity_dim=1, gravity_g=-9.7998e2)
