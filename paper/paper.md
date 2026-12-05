---
title: 'torch-fem: GPU-accelerated differentiable finite elements for solid mechanics and heat transfer in PyTorch'
tags:
  - Python
  - PyTorch
  - finite element method
  - differentiable simulation
  - solid mechanics
  - structural optimization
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
It solves large nonlinear problems with advanced solvers on CPUs and GPUs.
A simulation is an ordinary differentiable PyTorch operation and composes with neural networks like any other layer: a loss on the simulated response propagates back through the simulation to any input, from design variables and material parameters to network weights.
This makes finite element simulations a building block for gradient-based optimization, inverse problems, and machine learning models with a simulation in the loop.

# Statement of need

# State of the field

# Software design

# Research impact statement

# AI usage disclosure

# Author contributions

# Acknowledgements

# References
