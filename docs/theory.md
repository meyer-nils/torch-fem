---
icon: lucide/pi
---

# Theory

This page summarizes the formulations implemented in *torch-fem*: the [governing equations](#governing-equations) of mechanics and heat conduction, their [finite element discretization](#finite-element-method), the [analysis types](#analysis-types) that solve the discretized problem, and the [linear solvers](#linear-solvers) underneath. How gradients flow through these solves is covered in [Differentiability](differentiability.md).

## Governing equations

### Kinematics

Let $\Omega \subset \mathbb{R}^d$ denote the reference domain with material point $\mathbf{X}$ and displacement field $\mathbf{u}$. The deformed configuration is

$$
\mathbf{x} = \mathbf{X} + \mathbf{u}.
$$

<figure markdown="span">
![Reference domain with its boundaries and the deformed configuration](images/continuum_light.svg#only-light){ width="560" }
![Reference domain with its boundaries and the deformed configuration](images/continuum_dark.svg#only-dark){ width="560" }
<figcaption markdown="span">Reference domain $\Omega$ with its essential and natural boundary, and the deformed configuration (dashed).</figcaption>
</figure>

The deformation gradient is

$$
\mathbf{F} = \nabla \mathbf{x} = \mathbf{I} + \nabla \mathbf{u} = \mathbf{I} + \mathbf{H}
$$

with the displacement gradient $\mathbf{H} = \nabla \mathbf{u}$, whose components $H_{ij} = \partial u_i / \partial X_j$ are derivatives w.r.t. the reference configuration.

!!! info

    *torch-fem* is total Lagrangian for every material. Geometric nonlinearity is
    not a solver setting but a material property, declared by
    `Material.finite_strain`. A small-strain material uses only the symmetric part
    of $\mathbf{H}$, the strain $\pmb{\varepsilon}$, and does not distinguish
    between stress measures.

### Momentum balance

The fundamental equation of structural problems is the balance of linear momentum. In quasi-static settings (neglecting inertia), it reads

$$
\mathrm{div} \left( \mathbf{P} \right) + \mathbf{b} = \mathbf{0} \quad \mathbf{X} \in \Omega,
$$

where $\mathbf{P}$ is the first Piola-Kirchhoff stress and $\mathbf{b}$ is a body force per unit reference volume, such as gravity.

The boundary $\partial \Omega = \partial \Omega_E \cup \partial \Omega_N$ with $\partial \Omega_E \cap \partial \Omega_N = \emptyset$ is split into an *essential* boundary $\partial \Omega_E$, where displacements $\mathbf{u}_0$ are prescribed, and a *natural* boundary $\partial \Omega_N$, where tractions $\mathbf{t}$ are prescribed, as shown in the sketch above. The boundary value problem then reads

$$
\begin{aligned}
    \mathrm{div} \left( \mathbf{P} \right) + \mathbf{b} &= \mathbf{0}
        & \mathbf{X} &\in \Omega \\
    \mathbf{u} &= \mathbf{u}_0 
        & \mathbf{X} &\in \partial \Omega_E \\
    \mathbf{P} \cdot \mathbf{n} &= \mathbf{t}
        & \mathbf{X} &\in \partial \Omega_N
\end{aligned}
$$

with the outward unit normal $\mathbf{n}$. This is a second-order problem for the unknown displacement field $\mathbf{u}$.

### Heat conduction

Heat conduction has the same structure with a scalar unknown, the temperature $T$. The balance of energy in the steady state reads

$$
\begin{aligned}
    -\mathrm{div} \left( \mathbf{q} \right) + r &= 0
        & \mathbf{X} &\in \Omega \\
    T &= T_0
        & \mathbf{X} &\in \partial \Omega_E \\
    -\mathbf{q} \cdot \mathbf{n} &= \bar{q}
        & \mathbf{X} &\in \partial \Omega_N
\end{aligned}
$$

with the heat flux $\mathbf{q}$, a volumetric heat source $r$, prescribed temperatures $T_0$, and a prescribed heat inflow $\bar{q}$. A surface that exchanges heat with an ambient of temperature $T_\infty$ loses the flux $\mathbf{q} \cdot \mathbf{n} = h \left( T - T_\infty \right)$ with the heat transfer coefficient $h$. Since this flux depends on the unknown temperature, it contributes to both sides of the discretized system.

!!! info

    In *torch-fem*, every mechanics model has a thermal counterpart, e.g. `PlanarHeat` for `Planar`. Convection is added with `model.convection()`.

### Material models

The balance laws are closed by material models. In mechanics, they describe how the stress in a material depends on its deformation. In a general sense, we can formulate this for an isothermal material abstractly as

$$
 \mathbf{P} = \mathcal{F}(\mathbf{F}, \pmb{\alpha})
$$

with a function $\mathcal{F}$ that maps a deformation gradient $\mathbf{F}$ and material state vector $\pmb{\alpha}$ to a stress.

In heat conduction, the material model relates the heat flux to the temperature gradient, typically with Fourier's law

$$
\mathbf{q} = -\mathbf{k} \cdot \nabla T
$$

and the conductivity tensor $\mathbf{k}$.

!!! info

    *torch-fem* implements these relations incrementally in the `step()` method of each material, which also provides the algorithmic tangent used by the solver. See [Materials](materials/index.md) for details and all available models.

## Finite element method

The derivation below is written for mechanics. It carries over to heat conduction by replacing $\mathbf{u}$ with $T$, $\mathbf{P}$ with $-\mathbf{q}$, $\mathbf{t}$ with $\bar{q}$, and $\mathbf{b}$ with $r$.

### Weak form

To solve the *strong form* of the problem above, the displacement field has to be twice differentiable. We can relax that requirement by computing the *weak form*: we contract the equation with a test function $\mathbf{v} \in \mathcal{H}^1_0 (\Omega)$, i.e. a function that is zero at the essential boundary and has square integrable derivatives, integrate over the domain $\Omega$, and apply the divergence theorem. Using $\mathbf{v} = \mathbf{0}$ on $\partial \Omega_E$ and $\mathbf{P} \cdot \mathbf{n} = \mathbf{t}$ on $\partial \Omega_N$, the result is

$$
\int_{\partial \Omega_N} \mathbf{t} \cdot \mathbf{v} \,\mathrm{d}A
+ \int_\Omega \mathbf{b} \cdot \mathbf{v} \,\mathrm{d}V
- \int_\Omega \mathbf{P} : \nabla \mathbf{v} \,\mathrm{d}V = 0
\quad \forall \mathbf{v}.
$$

This is equivalent to the strong form as long as we require the equation to hold for arbitrary $\mathbf{v}$, and it may be interpreted as the principle of virtual work with the test function taking the role of a virtual displacement. The benefit of this formulation is that the solution $\mathbf{u}$ has to be only differentiable once.

In general, we cannot solve the weak form analytically on complex domains. The core idea of finite elements is the discretization of the continuous domain $\Omega$ into a finite number of small elements $\Omega_j$, on which the solution can be approximated with simple functions. Each integral of the weak form then becomes a sum of integrals over the elements.

### Shape functions and quadrature

Within each element $\Omega_j$, the solution is approximated with *shape functions*. These are simple polynomial functions that are continuous across element edges and defined on a *reference element* with local coordinates $\pmb{\xi}$. Any variable defined at the element nodes $\mathbf{a}_j$ can be interpolated in the element as

$$
a(\pmb{\xi}) = \mathbf{N}(\pmb{\xi}) \cdot \mathbf{a}_j
$$

with shape functions $\mathbf{N}(\pmb{\xi})$ that assume the value 1 at one node of the element and the value 0 at all other nodes. Their gradients w.r.t. the local coordinates

$$
\mathbf{B}^\textrm{ref}(\pmb{\xi}) = \nabla_\xi \mathbf{N}(\pmb{\xi})
$$

allow us to compute gradients of interpolated variables on the reference element. The same shape functions are used to interpolate the nodal positions $\mathbf{X}_j$ of an element (*isoparametric concept*). This defines the *Jacobian*

$$
\mathbf{J}_j(\pmb{\xi}) = \frac{\partial \mathbf{X}}{\partial \pmb{\xi}}
= \mathbf{B}^\textrm{ref}(\pmb{\xi}) \cdot \mathbf{X}_j,
$$

which maps between local and global coordinates. Employing the chain rule, gradients w.r.t. the global coordinates are

$$
\nabla a = \underbrace{\mathbf{J}_j^{-1}(\pmb{\xi}) \cdot \mathbf{B}^\textrm{ref}(\pmb{\xi})}_{\mathbf{B}(\pmb{\xi})} \cdot \mathbf{a}_j.
$$

Integrals over an element are evaluated numerically with *Gauss-Legendre quadrature* using tabulated positions $\pmb{\xi}^k$ and weights $w^k$ on the reference element:

$$
\int_{\Omega_j} f \,\mathrm{d}V
= \sum_{k} w^k \, \textrm{det}\left(\mathbf{J}_j(\pmb{\xi}^k)\right) f(\pmb{\xi}^k).
$$

The determinant of the Jacobian acts as a scaling factor between the reference element and the actual element.

!!! info

    In *torch-fem*, each element formulation provides exactly these ingredients: shape functions via `N()`, local derivatives via `B()`, and quadrature positions and weights via `ipoints` and `iweights`. See [Elements](elements/index.md) for all available element types and plots of their shape functions.

### Element matrices

Interpolating both $\mathbf{u}$ and $\mathbf{v}$ with shape functions turns the element integrals into sums over integration points. Denoting the gradient of the shape function of node $I$ by $\nabla N_I$, i.e. the $I$-th column of $\mathbf{B}(\pmb{\xi}^k)$, quadrature yields the internal nodal forces and the tangent stiffness of an element

$$
\begin{aligned}
\left(\mathbf{f}_j\right)_{aI} &= \sum_k w^k \, \textrm{det}\left(\mathbf{J}_j(\pmb{\xi}^k)\right) P_{ai} \frac{\partial N_I}{\partial X_i} \\
\left(\mathbf{k}_j\right)_{aIbJ} &= \sum_k w^k \, \textrm{det}\left(\mathbf{J}_j(\pmb{\xi}^k)\right) \frac{\partial N_I}{\partial X_i} \, \mathbb{C}_{aibl} \, \frac{\partial N_J}{\partial X_l},
\end{aligned}
$$

where the stress $\mathbf{P}$ and the algorithmic tangent $\mathbb{C}$ are provided by the material model at each integration point. The dynamic analyses additionally need the consistent mass matrix of an element

$$
\left(\mathbf{m}_j\right)_{aIbJ} = \sum_k w^k \, \textrm{det}\left(\mathbf{J}_j(\pmb{\xi}^k)\right) \rho \, N_I N_J \, \delta_{ab}
$$

with the density $\rho$. Its integrand is of higher order than that of the stiffness, so it has its own quadrature rule, `mass_ipoints` and `mass_iweights`.

!!! info

    *torch-fem* evaluates these expressions directly as batched tensor contractions of $\mathbf{B}$, the stress, and the tangent over all elements at once.

A model whose elements have fewer dimensions than the body they describe completes the volume integral analytically:

| Model | Volume element | Formulation |
| --- | --- | --- |
| [Solid](models/solid.md) | $\mathrm{d}V$ | As derived above. |
| [Planar](models/planar.md) | $d \,\mathrm{d}A$ | Thickness $d$. Plane stress or plane strain is a choice of material. |
| [Axisymmetric](models/axisymmetric.md) | $2 \pi r \,\mathrm{d}A$ | Cross section revolved around the axis, with the hoop strain $u_r / r$. |
| [Truss](models/truss.md) | $A \,\mathrm{d}L$ | Cross-sectional area $A$, with the gradient taken along the bar. |
| [Shell](models/shell.md) | $\mathrm{d}z \,\mathrm{d}A$ | Flat facets with three translations and three rotations per node. Membrane and bending stresses are integrated through the thickness. |

### Global assembly

Summing all element contributions and using the fact that the test function $\mathbf{v}$ is arbitrary yields one equation per degree of freedom, the residual

$$
\mathbf{R}(\mathbf{u}) = \mathbf{f}^\textrm{int}(\mathbf{u}) - \mathbf{f}^\textrm{ext} = \mathbf{0}.
$$

The internal forces $\mathbf{f}^\textrm{int}$ and the tangent stiffness $\mathbf{K} = \partial \mathbf{f}^\textrm{int} / \partial \mathbf{u}$ are assembled by adding the entries of each $\mathbf{f}_j$ and $\mathbf{k}_j$ at the positions of the corresponding global degrees of freedom. For a linear material and small strains, $\mathbf{f}^\textrm{int} = \mathbf{K} \cdot \mathbf{u}$ and the residual reduces to the linear system $\mathbf{K} \cdot \mathbf{u} = \mathbf{f}^\textrm{ext}$.

!!! info

    In *torch-fem*, this assembly is a vectorized scatter operation into a sparse tensor with a precomputed sparsity pattern.

### Boundary conditions

The traction and body force terms of the weak form reduce to consistent nodal forces, which make up $\mathbf{f}^\textrm{ext}$ together with concentrated nodal loads.

Degrees of freedom constrained on the essential boundary remain part of the system: their values are set directly to the prescribed displacements, and their equations are replaced by trivial identities by zeroing the corresponding stiffness entries and placing ones on the diagonal.

!!! info

    In *torch-fem*, nodal forces are set via `model.forces`, to which the [load integrators](models/index.md#loads) add distributed loads. Prescribed displacements are set via `model.displacements` and `model.constraints`. A thermal model has `model.heat_flux` and `model.temperatures` instead. Several models are coupled in an [Assembly](models/assembly.md), which enforces its kinematic constraints by eliminating the dependent degrees of freedom, so the system stays symmetric and needs no penalty parameter.

## Analysis types

Each analysis type has its own solve method on the model.

| Analysis | Method | Mechanics | Heat | Assembly |
| --- | --- | :---: | :---: | :---: |
| [Static](#static) | `solve()` | ✓ | ✓ | ✓ |
| [Arc-length](#arc-length) | `solve_arc_length()` | ✓ | – | – |
| [Modal](#modal) | `solve_modes()` | ✓ | – | – |
| [Harmonic](#harmonic) | `solve_harmonic()` | ✓ | – | – |
| [Transient](#transient) | `time_integration()` | – | ✓ | – |

### Static

The external loads are scaled by a sequence of load factors $\lambda_0 = 0, \lambda_1, \dots, \lambda_N$, which typically rise to 1 but may also fall again to describe a load cycle. Each increment solves the residual equation with a Newton-Raphson method: in every iteration, the linearized system

$$
\mathbf{K} \cdot \delta \mathbf{u} = -\mathbf{R}(\mathbf{u})
$$

is solved for a correction $\delta \mathbf{u}$ with the tangent stiffness $\mathbf{K}$ assembled from the algorithmic material tangents. For linear problems, this converges in a single iteration.

If an increment does not converge, it is cut back: the increment is subdivided and retried from the last converged state, and the substep is grown again after each success. The subdivision changes only the internal load path.

!!! info "`solve()` · Mechanics · Heat · Assembly"

    The load factors are passed as `increments`, and results are always reported at exactly these values. An increment is cut back after `max_iter` iterations.

### Arc-length

Load control fails at a limit point, where the load has to decrease for the path to continue. The arc-length method makes the load factor $\lambda$ an additional unknown and closes the system with a constraint on the displacement increment $\Delta \mathbf{u}$ of each step, which has the length $\Delta s$:

$$
\begin{aligned}
    \mathbf{f}^\textrm{int}(\mathbf{u}) - \lambda \mathbf{f}^\textrm{ext} &= \mathbf{0} \\
    \Delta \mathbf{u} \cdot \Delta \mathbf{u} &= \Delta s^2.
\end{aligned}
$$

Each step is predicted along the tangent of the path in the direction of the previous step and corrected with Newton-Raphson iterations on both equations.

!!! info "`solve_arc_length()` · Mechanics"

    $\Delta s$ follows from the first load increment, and the linear solver is direct, since the bordered tangent is not symmetric. The [Lee frame](examples/basic/planar/lee_frame.html) shows a snap-back.

### Modal

Free vibrations $\mathbf{u}(t) = \pmb{\phi} \, e^{i \omega t}$ of the undamped linear system $\mathbf{M} \cdot \ddot{\mathbf{u}} + \mathbf{K} \cdot \mathbf{u} = \mathbf{0}$ with the mass matrix $\mathbf{M}$ satisfy the generalized eigenvalue problem

$$
\mathbf{K} \cdot \pmb{\phi} = \omega^2 \mathbf{M} \cdot \pmb{\phi}
$$

for the natural frequencies $\omega$ and the mode shapes $\pmb{\phi}$.

!!! info "`solve_modes()` · Mechanics"

    The lowest eigenpairs are returned, as in the [modal analysis example](examples/basic/planar/modal.html). Gradients are available for the eigenvalues only, the mode shapes are detached.

### Harmonic

Under a harmonic load $\mathbf{f} e^{i \Omega t}$, the steady-state response of the linear system is $\mathbf{U} e^{i \Omega t}$ with complex displacement amplitudes $\mathbf{U}$ that follow from

$$
\left( \mathbf{K} - \Omega^2 \mathbf{M} + i \Omega \mathbf{C} \right) \cdot \mathbf{U} = \mathbf{f}
$$

for each excitation frequency $\Omega$. The damping matrix is of Rayleigh type, $\mathbf{C} = \alpha \mathbf{M} + \beta \mathbf{K}$, and a structural loss factor $\eta$ adds the imaginary stiffness $i \eta \mathbf{K}$.

!!! info "`solve_harmonic()` · Mechanics"

    The linear solver is direct by default, since the system is indefinite above the first natural frequency. See the [harmonic response example](examples/basic/planar/harmonic.html).

### Transient

Without the steady-state assumption, the discretized heat equation is

$$
\mathbf{M} \cdot \dot{\mathbf{T}} + \mathbf{f}^\textrm{int}(\mathbf{T}) = \mathbf{f}^\textrm{ext},
$$

where the density in $\mathbf{M}$ takes the role of the volumetric heat capacity. It is integrated with the implicit trapezoidal rule: each time step $\Delta t$ solves

$$
\mathbf{M} \cdot \left( \mathbf{T}_{n+1} - \mathbf{T}_n \right)
+ \frac{\Delta t}{2} \left( \mathbf{f}^\textrm{int}_{n} + \mathbf{f}^\textrm{int}_{n+1} - 2 \mathbf{f}^\textrm{ext} \right) = \mathbf{0}
$$

for $\mathbf{T}_{n+1}$ with a Newton-Raphson method.

!!! info "`time_integration()` · Heat"

    The integration starts from `model.temperatures` as the initial condition and takes steps of at most `delta_t`. See the [transient heat conduction example](examples/basic/planar/thermal_transient.html).

## Stabilization and regularization

Two optional terms extend the residual of the static analysis.

### Viscous stabilization

Locally unstable problems such as buckling or snap-through have a singular or indefinite tangent stiffness and stall the Newton-Raphson iterations. A viscous force damps them:

$$
\mathbf{R}(\mathbf{u}) = \mathbf{f}^\textrm{int}(\mathbf{u}) + \alpha \mathbf{M} \cdot \frac{\Delta \mathbf{u}}{\Delta \lambda} - \mathbf{f}^\textrm{ext} = \mathbf{0},
$$

where $\Delta \mathbf{u}/\Delta \lambda$, the displacement increment over the load increment, is the nodal velocity with respect to the pseudo time of the load increments and the tangent stiffness is augmented by $\alpha \mathbf{M} / \Delta \lambda$.

The viscous forces vanish as the solution approaches a stable equilibrium, so a sufficiently small damping factor $\alpha$ barely perturbs the result. To verify this, the dissipated energy should stay small compared to the strain energy.

!!! info

    The `alpha` argument of `solve()` sets the damping factor, and the default $\alpha = 0$ disables stabilization. The dissipated energy is accumulated per increment in `model.stabilization_energy`. This matches the Abaqus `*STATIC, STABILIZE` option with a specified damping factor and its `ALLSD` energy output. Abaqus assumes a unit density in $\mathbf{M}$, which is the default of `material.rho`.

### Second gradient regularization

The very soft fictitious material of third medium contact distorts excessively before contact. It is regularized with an energy on the second gradient of the displacement

$$
\Pi^\textrm{reg} = \int_{\Omega} \frac{k}{2} \nabla\nabla\mathbf{u} \mathbin{\vdots} \nabla\nabla\mathbf{u} \,\mathrm{d}V
$$

with a modulus $k$. Its element matrix is constant and built from the second derivatives of the shape functions, which calls for quadratic elements.

!!! info

    The `hessian_modulus` argument of `solve()` sets $k$, and `integrate_hessian()` builds the element matrix, including the curvature of curved elements. The [third medium contact example](examples/basic/planar/third_medium_contact.html) shows its use.

## Linear solvers

The sparse system of each Newton iteration is solved either directly, by factorizing $\mathbf{K}$, or iteratively, by a Krylov method that needs no more than the product $\mathbf{K} \mathbf{v}$. The `method` argument of `solve()` names the algorithm (`"direct"`, `"cg"`, `"bicgstab"`) and `preconditioner` names what accelerates it (`"amg"`, `"jacobi"`, `"none"`).

Left at their default `None`, both are resolved per solve. A factorization costs more than a Krylov solve beyond a few tens of thousands of unknowns, so small systems go direct. Larger ones go to conjugate gradients where the tangent is symmetric, which a material declares through `Material.symmetric_tangent`, and to the biconjugate gradient stabilized method where it is not. An algebraic multigrid preconditioner is worth its setup on elasticity, whose smooth error modes a Jacobi diagonal leaves untouched, so it is used wherever an implementation is installed.

| Condition | Method | Preconditioner | Library |
| --- | --- | --- | --- |
| Below 10 000 DOF | `direct` | `none` | Pardiso, else SuperLU |
| Larger, CPU | `cg` or `bicgstab` | `amg` | pyamg hierarchy, cycled in PyTorch |
| Larger, CUDA with AmgX | `cg` or `bicgstab` | `amg` | AmgX |
| Larger, CUDA without AmgX | `cg` or `bicgstab` | `jacobi` | PyTorch |

The threshold is one compromise for all models, as the true crossover is lower for a solid and higher for a shell. A solid of a few thousand DOF that is solved many times, as in a nonlinear analysis or an optimization, can be faster with `method="cg"`.

How gradients pass through these solves with adjoint equations is described in [Differentiability](differentiability.md).
