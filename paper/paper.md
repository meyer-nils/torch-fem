---
title: 'torch-fem: GPU-accelerated differentiable finite elements for solid mechanics and heat transfer in PyTorch'
tags:
  - Python
  - PyTorch
  - finite element method
  - differentiable simulation
  - solid mechanics
  - heat transfer
  - structural optimization
  - inverse problems
  - scientific machine learning
authors:
  - name: Nils Meyer
    orcid: 0000-0001-6291-6741
    corresponding: true
    affiliation: 1
  - name: Constantin Krauß
    orcid: 0000-0003-3401-2619
    affiliation: 2
  - name: Julian Greif
    orcid: 0009-0008-7519-5283
    affiliation: 1
  - name: Leon Böhmer
    orcid: 0009-0007-1302-908X
    affiliation: 1
affiliations:
  - name: Institute of Materials Resource Management, University of Augsburg, Germany
    index: 1
    ror: 03p14d497
  - name: Institute of Vehicle System Technology, Karlsruhe Institute of Technology, Germany
    index: 2
    ror: 04t3en479
date: 17 December 2026
bibliography: paper.bib
---

# Summary

*torch-fem* started as a teaching tool for a structural optimization course.
Students who had learned gradient descent with PyTorch [@paszke2019; @ansel2024] could optimize structures with a simple finite element solver written in the same framework, using its automatic differentiation.
This design choice has remained the core of the package and explains its name.

Since then, *torch-fem* has grown into a differentiable finite element solver for solid mechanics and heat transfer.
It handles large nonlinear problems with advanced solvers on CPUs and GPUs.
A simulation is an ordinary differentiable PyTorch operation and composes with neural networks like any other layer: a loss on the simulated response propagates back through the simulation to any input, from design variables and material parameters to network weights.
*torch-fem* ships with a broad gallery of example notebooks, from heat conduction and composite design to large hyperelastic deformations (\autoref{fig:gallery}).

![Examples from the gallery: topology optimization of a 3D heat sink, concurrent topology and fiber orientation optimization of a planar cantilever, the layup of a composite overwrapped pressure vessel (COPV) with an aluminum liner and ±15° helical plies (thicknesses exaggerated), and large deformation of a hyperelastic C-shaped cantilever closing its gap through third medium contact.\label{fig:gallery}](gallery.png){ width="13.22cm" }

# Statement of need

Gradient-based optimization, inverse problems, and machine learning models with a simulation in the loop all need gradients of a simulated response with respect to many inputs.
Finite differences would require an additional simulation per input, whereas the adjoint method computes all of them at a cost independent of their number.
Commercial finite element tools offer such adjoint-based optimization, but only within the objectives, design variables, and material models their vendors support.
Outside these limits, researchers must either derive the adjoint by hand, a laborious and error-prone task, or turn to open-source frameworks that automate it (see the next section).
Even then, coupling the solver to a machine learning framework takes extra work: data crosses framework and device boundaries, and the adjoint must be wrapped as a custom backward pass.

*torch-fem* is designed for researchers in design optimization to explore new objectives and constraints, in material modeling to identify constitutive parameters from experiments, and in scientific machine learning to place a physics-based differentiable simulator in the training loop.
It also serves teaching, where students explore optimization without deriving sensitivities first.
For all of them, the simulation is an ordinary PyTorch operation, so any gradient-based method applies without extra derivation work, on the same hardware that trains neural networks.

# State of the field

We focus on tools usable from Python, where machine learning workflows run.
Established open-source finite element frameworks such as DOLFINx (FEniCSx) [@baratta2025], Firedrake [@ham2023], SfePy [@cimrman2019], and scikit-fem [@gustafsson2020] solve general weak forms but do not provide gradients of the simulation themselves.
FElupe [@dutzler2025], covering solid mechanics, heat transfer, and truss elements, and PyTorch-FEA [@liang2023], targeting soft-tissue biomechanics in PyTorch, are closer in scope but use automatic differentiation only to derive forces and tangents, not gradients of the simulation.
Add-on tools close this gap: the pyadjoint library [@mitusch2019] derives adjoints automatically for Firedrake and, through dolfinx-adjoint, for DOLFINx.
A dedicated coupling connects Firedrake to PyTorch [@bouziani2023].
These approaches make existing solvers differentiable but leave the boundary to a machine learning framework described above.

Differentiable solvers written natively in an automatic differentiation framework avoid this boundary.
General-purpose ones express a problem as a weak form of fields on a mesh: JAX-FEM [@xue2023] in JAX, warp.fem [@macklin2022] in NVIDIA Warp, and TensorMesh, built on the TensorGalerkin assembly [@wen2026], in PyTorch.
This abstraction covers many PDEs, but structural elements do not fit it naturally, because their nodal unknowns differ from the spatial dimension of the element: a truss carries three-dimensional displacements on a line, and a shell adds rotations on a surface.
Domain-specific solvers include such elements directly: JAX-SSO [@wu2024] provides beam, truss, and shell elements for linear structural analysis in JAX.

*torch-fem* is differentiable, specific to solid mechanics and heat transfer, and native to PyTorch.
It provides continuum, truss, and shell elements, path-dependent materials with plasticity and damage, and nonlinear solvers, all as PyTorch operations.
Contributing these elsewhere would mean working against a weak-form abstraction, porting a NumPy core to an automatic differentiation framework, or crossing from JAX to PyTorch.
*torch-fem* was also published two years before TensorMesh.

# Software design

A simulation in *torch-fem* proceeds in load increments (\autoref{fig:newton}).
Increment $n$ maps the state $\mathbf{s}_{n-1} = (\mathbf{u}_{n-1}, \mathbf{F}_{n-1}, \boldsymbol{\sigma}_{n-1}, \boldsymbol{\alpha}_{n-1})$ of displacements, deformation gradient, stress, and internal variables to $\mathbf{s}_n$, given parameters $\boldsymbol{\theta}$ such as material properties, geometry, or loads.
In heat transfer, temperature, its gradient, and heat flux take the place of displacements, deformation gradient, and stress.
In each increment, the material models are evaluated at all integration points, the element contributions are assembled into a sparse system, and Newton iterations drive the residual $\mathbf{r}$ to zero with the tangent $\mathbf{K} = \partial\mathbf{r}/\partial\mathbf{u}_n$.

![Forward and backward pass of the Newton solve in load increment $n$. Blue marks what the autograd graph records: the outline encloses the whole solve as a single node, and everything in grey runs outside the graph.\label{fig:newton}](newton_adjoint.png){ width="13.22cm" }

Each model combines a geometry (solid, planar, axisymmetric, shell, or truss) with a type of physics (mechanics or heat transfer).
The geometry defines the kinematics and the degrees of freedom per node, so shells and trusses carry their own unknowns, while the physics defines residual, tangent, and solver once for all geometries.
Element shape-function derivatives follow from automatic differentiation, so a new element needs its shape functions and quadrature rule but no hand-written derivatives.

All elements and integration points are processed at once as batched tensors.
This keeps GPUs busy and makes the same code fast on CPUs without a compilation step, at the cost of memory.
Element stiffness matrices are integrated in chunks to limit temporary memory but are stored for all elements at once, so peak memory is reached during element integration rather than in the solver.

The material interface follows that of Abaqus user materials (UMATs).
A material's `step` function receives the increment of the displacement gradient together with the stress and internal state variables of the last converged increment, and returns the updated stress $\boldsymbol{\sigma}_n$, state $\boldsymbol{\alpha}_n$, and algorithmic tangent $\mathbb{C}_n$.
Written in PyTorch, every material is differentiable, and a new material only needs to implement this function.
Its tangent can be derived analytically or obtained by automatic differentiation.

The Newton solver is wrapped in a custom autograd function.
Its forward iterations, each a correction $\mathbf{K}\,\delta\mathbf{u} = -\mathbf{r}$, record no computational graph.
For a loss $\mathcal{L}$, the backward pass solves one adjoint system $\mathbf{K}^\top\boldsymbol{\lambda} = \partial \mathcal{L}/\partial\mathbf{u}_n$ at the converged state of each increment.
Only $\mathbf{u}_n$ enters its right-hand side, because the rest of $\mathbf{s}_n$ follows from $\mathbf{u}_n$ by one tracked material evaluation.
Autograd then pulls $-\boldsymbol{\lambda}$ back through one residual evaluation, which yields the gradients with respect to $\boldsymbol{\theta}$ and $\mathbf{s}_{n-1}$.
The gradient with respect to $\mathbf{s}_{n-1}$ continues the backward pass into the previous increment.
Gradient cost and memory therefore do not grow with the number of Newton iterations.
Since the solve records no graph, the user declares $\boldsymbol{\theta}$ explicitly, by passing the tensors as `differentiable_parameters` to `solve(...)`.

All linear systems, from Newton corrections to adjoint solves, pass through one sparse solver interface.
It dispatches to a built-in PyTorch Krylov solver or to non-differentiable backends such as SciPy [@virtanen2020], Intel MKL PARDISO, or AmgX [@naumov2015].
Adjoint solves use the same backend and reuse the tangent and the preconditioner of the forward pass, such as an algebraic multigrid hierarchy built by PyAMG [@bell2023].
Where a linear solve enters the autograd graph directly, as in transient heat transfer, a custom autograd function supplies its backward pass in the same way.
*torch-fem* can thus use the fastest available solver on each device without requiring differentiable implementations, while the gradient accuracy of iterative solvers is bounded by their tolerance.

\autoref{fig:benchmark} shows the resulting time and peak memory for a linear elastic cube of hexahedral elements, covering a forward solve and the backward pass of a scalar loss, the sum of all displacements.
Further machines and benchmarks, including heat transfer and nonlinear problems, are in the [documentation](https://meyer-nils.github.io/torch-fem/performance/).

![Time (left) and peak memory (right) for setup, forward solve, and backward pass of a linear elastic cube (inset) over its degrees of freedom. Dotted lines are CPUs, solid lines GPUs. All runs use double precision and the conjugate gradient method of the built-in PyTorch solver, preconditioned with an algebraic multigrid hierarchy from PyAMG on the CPUs and with Jacobi on the GPUs.\label{fig:benchmark}](cube_benchmark.png){ width="13.22cm" }

# Research impact statement

*torch-fem* has been used in several studies on composite materials, where it provides the gradients for optimization, identification, and learning.
These studies optimize the patch layout of C/C-SiC plates [@riesner2026], identify local fiber orientations from digital image correlation [@meyer2024], and predict the warpage of fiber-reinforced injection-molded parts in combination with geometric feature learning [@greif2026].
Independent groups use it as well.
@berger2026 embed it as the physical verification in an agentic design loop for engineering CAD.
The Mosaic benchmark suite [@rehmann2026] packages it as a Tesseract component [@hafner2025], which other pipelines can build on, and compares it with other differentiable solvers on gradient accuracy, cost, and memory.
Many of the example notebooks are validated against Abaqus reference solutions whose input decks are part of the repository.

# AI usage disclosure

The authors used GitHub Copilot for code completion throughout development.
Since June 2026, they have increasingly used Claude Code (Anthropic), mainly with Claude Opus 4.8, 5, and 5.5, to implement changes they designed.
This includes the AmgX bindings, parts of the solver infrastructure, new models such as the axisymmetric ones, refactoring, and bug fixes, as well as tests, example notebooks, documentation, and benchmark scripts.
Claude Code, mainly with Claude Opus 5.5, also drafted text and figures of this paper, which the authors revised.
The authors made all architectural and design decisions and reviewed and validated every AI-generated change before it was merged, modifying it where needed.
Continuous integration runs the test suite on every change to the main branch, example results are compared with Abaqus reference solutions, and example notebooks and benchmarks are rerun before and after changes.

# Author contributions

N.M. conceived and leads the project, developed most of the software, and prepared the paper.
C.K. implemented the heat transfer formulation and reviewed the paper.
J.G. and L.B. applied *torch-fem* in their research, ran benchmarks and validation, and reviewed the paper.

# Acknowledgements

We thank all contributors to *torch-fem*, in particular Andrew Everall for transversely isotropic elasticity and improvements of the sparse solvers, Johann Bouwer for the arc-length solver, Yvan Blanchard for laminate modeling, Chen-Yang Su for homogenization, Ricardo Thisted for images of the example gallery, and Vamshidhar Reddy for the harmonic response analysis.
The authors gratefully acknowledge the resources on the LiCCA and LiCCAG HPC clusters of the University of Augsburg, co-funded by the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation), Project-IDs 499211671 and 572310035.
Development of *torch-fem* was funded by the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation), Project-ID 549797608, and by the Bavarian State Ministry of Science and the Arts.

# References
