---
icon: lucide/pi
---

# Theory

This page summarizes the continuum mechanics and finite-element formulations implemented in *torch-fem*. The implementation supports solving mechanical problems with differentiable solution operators built on PyTorch autograd.

## Mechanics

### Kinematics

Let $\Omega \subset \mathbb{R}^d$ denote the reference domain with material point $\mathbf{X}$ and displacement field $\mathbf{u}$. The deformed configuration is

$$
\mathbf{x} = \mathbf{X} + \mathbf{u},
$$

and the deformation gradient is

$$
\mathbf{F} = \nabla \mathbf{x} = \mathbf{I} + \nabla \mathbf{u} = \mathbf{I} + \mathbf{H}
$$

with the displacement gradient $\mathbf{H} = \nabla \mathbf{u}$, where the operator $\nabla \mathbf{u} = \frac{\partial u_i}{\partial X_j}$ denotes the gradient w.r.t. the reference configuration.

!!! info

    *torch-fem* is total Lagrangian for every material. Geometric nonlinearity is
    not a solver setting but a material property, declared by
    `Material.finite_strain`.

### Momentum balance

The fundamental equation to solve in static structural problems is the balance of linear momentum. In quasi-static settings (neglecting inertia) and without body forces (neglecting gravity), it reads

$$
\mathrm{div} \left( \mathbf{P} \right) = \mathbf{0} \quad \mathbf{X} \in \Omega,
$$

where $\mathbf{P}$ is the first Piola-Kirchhoff stress.

The boundary $\partial \Omega = \partial \Omega_E \cup \partial \Omega_N$ with $\partial \Omega_E \cap \partial \Omega_N = \emptyset$ is split into an *essential* boundary $\partial \Omega_E$, where displacements $\mathbf{u}_0$ are prescribed, and a *natural* boundary $\partial \Omega_N$, where tractions $\mathbf{t}$ are prescribed. The boundary value problem then reads

$$
\begin{aligned}
    \mathrm{div} \left( \mathbf{P} \right) &= \mathbf{0}
        & \mathbf{X} &\in \Omega \\
    \mathbf{u} &= \mathbf{u}_0 
        & \mathbf{X} &\in \partial \Omega_E \\
    \mathbf{P} \cdot \mathbf{n} &= \mathbf{t}
        & \mathbf{X} &\in \partial \Omega_N
\end{aligned}
$$

with the outward unit normal $\mathbf{n}$. This is a second-order problem for the unknown displacement field $\mathbf{u}$.

### Material models

Material models describe how the stress in a material depends on its deformation. In a general sense, we can formulate this for an isothermal material abstractly as

$$
 \mathbf{P} = \mathcal{F}(\mathbf{F}, \pmb{\alpha})
$$

with a function $\mathcal{F}$ that maps a deformation gradient $\mathbf{F}$ and material state vector $\pmb{\alpha}$ to a stress.

!!! info

    *torch-fem* implements this relation incrementally in the `step()` method of each material, which also provides the algorithmic tangent used by the solver. See [Materials](materials/index.md) for details and all available models.

## Finite element method

### Weak form

To solve the *strong form* of the problem above, the displacement field has to be twice differentiable. We can relax that requirement by computing the *weak form*: we contract the equation with a test function $\mathbf{v} \in \mathcal{H}^1_0 (\Omega)$, i.e. a function that is zero at the essential boundary and has square integrable derivatives, integrate over the domain $\Omega$, and apply the divergence theorem. Using $\mathbf{v} = \mathbf{0}$ on $\partial \Omega_E$ and $\mathbf{P} \cdot \mathbf{n} = \mathbf{t}$ on $\partial \Omega_N$, the result is

$$
\int_{\partial \Omega_N} \mathbf{t} \cdot \mathbf{v} \,\mathrm{d}A
- \int_\Omega \mathbf{P} : \nabla \mathbf{v} \,\mathrm{d}V = 0
\quad \forall \mathbf{v}.
$$

This is equivalent to the strong form as long as we require the equation to hold for arbitrary $\mathbf{v}$, and it may be interpreted as the principle of virtual work with the test function taking the role of a virtual displacement. The benefit of this formulation is that the solution $\mathbf{u}$ has to be only differentiable once.

### Discretization

In general, we cannot solve the weak form analytically on complex domains. The core idea of finite elements is the discretization of the continuous domain $\Omega$ into a finite number of $M$ small elements $\Omega_j$, on which the solution can be approximated with simple functions. The weak form then becomes a sum over all elements

$$
\sum_{j=1}^{M} \int_{\partial \Omega_{N,j}} \mathbf{t} \cdot \mathbf{v} \,\mathrm{d}A
- \sum_{j=1}^{M} \int_{\Omega_j} \mathbf{P} : \nabla \mathbf{v} \,\mathrm{d}V = 0
\quad \forall \mathbf{v}.
$$

### Shape functions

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
\left(\mathbf{f}_j\right)_{aI} = \sum_k w^k \, \textrm{det}\left(\mathbf{J}_j(\pmb{\xi}^k)\right) P_{ai} \frac{\partial N_I}{\partial X_i}
\quad \textrm{and} \quad
\left(\mathbf{k}_j\right)_{aIbJ} = \sum_k w^k \, \textrm{det}\left(\mathbf{J}_j(\pmb{\xi}^k)\right) \frac{\partial N_I}{\partial X_i} \, \mathbb{C}_{aibl} \, \frac{\partial N_J}{\partial X_l},
$$

where the stress $\mathbf{P}$ and the algorithmic tangent $\mathbb{C}$ are provided by the material model at each integration point. *torch-fem* evaluates these expressions directly as batched tensor contractions of $\mathbf{B}$, the stress, and the tangent over all elements at once. For planar models, the contributions are additionally scaled with the element thickness $d_j$, and for trusses with cross-sectional areas.

The boundary traction term reduces analogously to consistent nodal forces $\mathbf{f}^\Gamma_j$. In *torch-fem*, such nodal forces are prescribed directly via `model.forces`, and prescribed displacements $\mathbf{u}_0$ are set via `model.displacements` and `model.constraints`.

### Assembly

Summing all element contributions and using the fact that the test function $\mathbf{v}$ is arbitrary yields a global equation system

$$
\mathbf{K} \cdot \mathbf{u} = \mathbf{f},
$$

which is assembled by adding the entries of each element stiffness matrix $\mathbf{k}_j$ at the positions of the corresponding global degrees of freedom. In *torch-fem*, this assembly is a vectorized scatter operation into a sparse tensor with a precomputed sparsity pattern.

Degrees of freedom constrained on the essential boundary remain part of this system: their values are set directly to the prescribed displacements, and their equations are replaced by trivial identities by zeroing the corresponding stiffness entries within the fixed sparsity pattern and placing ones on the diagonal.

## Solution procedure

In the general nonlinear case, the discretized problem is a root-finding problem for the residual

$$
\mathbf{R}(\mathbf{u}) = \mathbf{f}^\textrm{int}(\mathbf{u}) - \mathbf{f}^\textrm{ext} = \mathbf{0}.
$$

The external loads are applied in load increments $0 = \lambda_0 < \lambda_1 < \dots < \lambda_N = 1$ and each increment is solved with a Newton-Raphson method: in every iteration, the linearized system

$$
\mathbf{K} \cdot \Delta \mathbf{u} = -\mathbf{R}(\mathbf{u})
$$

is solved with the tangent stiffness $\mathbf{K}$ assembled from the algorithmic material tangents. For linear problems, this converges in a single iteration.

If an increment does not converge within `max_iter` iterations, it is cut back: the increment is subdivided and retried from the last converged state, and the substep is grown again after each success. Results are always reported at the requested increments $\lambda_n$, so the subdivision changes only the internal load path.

### Viscous stabilization

Locally unstable problems such as buckling or snap-through have a singular or indefinite tangent stiffness and stall the Newton-Raphson iterations. The `alpha` argument of `solve()` damps them with a viscous force

$$
\mathbf{R}(\mathbf{u}) = \mathbf{f}^\textrm{int}(\mathbf{u}) + \alpha \mathbf{M} \cdot \frac{\Delta \mathbf{u}}{\Delta \lambda} - \mathbf{f}^\textrm{ext} = \mathbf{0},
$$

where $\Delta \mathbf{u}/\Delta \lambda$ is the nodal velocity with respect to the pseudo time of the load increments and the tangent stiffness is augmented by $\alpha \mathbf{M} / \Delta \lambda$. This matches the Abaqus `*STATIC, STABILIZE` option with a specified damping factor, which assumes a unit density in $\mathbf{M}$ — the default of `material.rho`.

The viscous forces vanish as the solution approaches a stable equilibrium, so a sufficiently small $\alpha$ barely perturbs the result. To verify this, the dissipated energy is accumulated per increment in `model.stabilization_energy` (the Abaqus `ALLSD` output) and should stay small compared to the strain energy. The default $\alpha = 0$ disables stabilization.

### Second gradient regularization

The very soft fictitious material of third medium contact distorts excessively before contact. The `hessian_modulus` argument of `solve()` regularizes it with the energy

$$
\Pi^\textrm{reg} = \int_{\Omega_0} \frac{k}{2} \nabla\nabla\mathbf{u} \mathbin{\vdots} \nabla\nabla\mathbf{u} \, dV,
$$

whose constant element matrix `integrate_hessian()` builds from the second derivatives of quadratic shape functions, including the curvature of curved elements. The [third medium contact example](examples/basic/planar/third_medium_contact.html) shows its use.

### Linear solvers

The sparse system of each Newton iteration is solved either directly, by factorizing $\mathbf{K}$, or iteratively, by a Krylov method that needs no more than the product $\mathbf{K} \mathbf{v}$. The `method` argument of `solve()` names the algorithm (`"direct"`, `"cg"`, `"bicgstab"`) and `preconditioner` names what accelerates it (`"amg"`, `"jacobi"`, `"none"`).

Left at their default `None`, both are resolved per solve. A factorization costs more than a Krylov solve beyond a few tens of thousands of unknowns, so small systems go direct. Larger ones go to conjugate gradients where the tangent is symmetric, which a material declares through `Material.symmetric_tangent`, and to the biconjugate gradient stabilized method where it is not. An algebraic multigrid preconditioner is worth its setup on elasticity, whose smooth error modes a Jacobi diagonal leaves untouched, so it is used wherever an implementation is installed.

| Condition | `method` | `preconditioner` | Library |
| --- | --- | --- | --- |
| Below 10 000 DOF | `direct` | `none` | Pardiso, else SuperLU |
| Larger, CPU | `cg` or `bicgstab` | `amg` | pyamg hierarchy, cycled in PyTorch |
| Larger, CUDA with AmgX | `cg` or `bicgstab` | `amg` | AmgX |
| Larger, CUDA without AmgX | `cg` or `bicgstab` | `jacobi` | PyTorch |

### Analysis types

Each analysis type has its own solve method on the model.

| Method | Mechanics / Heat / Assembly | Use it for | Notes |
| --- | :---: | --- | --- |
| `solve()` | ✓ / ✓ / ✓ | Static equilibrium or steady conduction with a monotonically rising load path. A linear model converges in one iteration. | Linear solver selected as described above. |
| `solve_arc_length()` | ✓ / – / – | Equilibrium paths through limit points, as in the snap-back of the [Lee frame](examples/basic/planar/lee_frame.html). | Direct linear solver, since the system is unsymmetric. |
| `solve_modes()` | ✓ / – / – | Natural frequencies $\omega$ and [mode shapes](examples/basic/planar/modal.html) $\boldsymbol{\phi}$ from $\mathbf{K} \cdot \boldsymbol{\phi} = \omega^2 \mathbf{M} \cdot \boldsymbol{\phi}$ with the mass matrix $\mathbf{M}$. | Gradients for the eigenvalues only, the mode shapes are detached. |
| `solve_harmonic()` | ✓ / – / – | [Complex displacement amplitudes](examples/basic/planar/harmonic.html) $\mathbf{U}$ under a harmonic load $\mathbf{f} e^{i \Omega t}$ from $(\mathbf{K} - \Omega^2 \mathbf{M} + i \Omega \mathbf{C}) \cdot \mathbf{U} = \mathbf{f}$ for each excitation frequency $\Omega$, with the damping matrix $\mathbf{C}$. | Direct linear solver by default, since the system is indefinite above the first natural frequency. |
| `time_integration()` | – / ✓ / – | [Transient heat conduction](examples/basic/planar/thermal_transient.html), integrated implicitly in time. | Linear solver selected as described above. |