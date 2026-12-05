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
    affiliation: 2
  - name: Julian Greif
    orcid: 0009-0008-7519-5283
    affiliation: 1
  - name: Leon Böhmer
    affiliation: 1
affiliations:
  - name: Institute of Materials Resource Management, University of Augsburg, Germany
    index: 1
  - name: Karlsruhe Institute of Technology, Germany
    index: 2
date: 05 December 2026
bibliography: paper.bib
---

# Summary

*torch-fem* started as a teaching tool for a structural optimization course.
Students who had learned gradient descent with PyTorch [@paszke2019; @ansel2024] could optimize structures with a simple finite element solver written in the same framework, using its automatic differentiation.
This design choice has remained the core of the package and explains its name.

Since then, *torch-fem* has grown into a differentiable finite element solver for solid mechanics and heat transfer.
It handles large nonlinear problems with advanced solvers on CPUs and GPUs.
A simulation is an ordinary differentiable PyTorch operation and composes with neural networks like any other layer: a loss on the simulated response propagates back through the simulation to any input, from design variables and material parameters to network weights.

# Statement of need

Gradient-based optimization, inverse problems, and machine learning models with a simulation in the loop all need gradients of a simulated response with respect to many inputs.
Finite differences would require an additional simulation per input, whereas the adjoint method computes all of them at a cost independent of their number.
Commercial finite element tools offer such adjoint-based optimization, but only within the objectives, design variables, and material models their vendors support.
Outside these limits, researchers must either derive the adjoint by hand, a laborious and error-prone task, or turn to open-source frameworks that automate it (see the next section).
Even then, coupling the solver to a machine learning framework takes extra work: data crosses framework and device boundaries, and the adjoint must be wrapped as a custom backward pass.

*torch-fem* is designed for researchers in design optimization who explore new objectives and constraints, in material modeling who identify constitutive parameters from experiments, and in scientific machine learning who need a physics-based differentiable simulator instead of a surrogate in the training loop.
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

# Research impact statement

# AI usage disclosure

# Acknowledgements

# References
