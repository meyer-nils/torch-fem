[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
![PyPI - Python Version](https://img.shields.io/pypi/pyversions/torch-fem)
[![PyPI - Version](https://img.shields.io/pypi/v/torch-fem)](https://pypi.org/project/torch-fem/)
[![Tests](https://github.com/meyer-nils/torch-fem/actions/workflows/python-package.yml/badge.svg)](https://github.com/meyer-nils/torch-fem/actions/workflows/python-package.yml)
[![Binder](https://mybinder.org/badge_logo.svg)](https://mybinder.org/v2/gh/meyer-nils/torch-fem/HEAD)
[![DOI](https://zenodo.org/badge/651011204.svg)](https://doi.org/10.5281/zenodo.20306384)

<p align="center">
  <a href="https://meyer-nils.github.io/torch-fem"><b>Documentation</b></a> ·
  <a href="https://meyer-nils.github.io/torch-fem/examples/"><b>Examples</b></a> ·
  <a href="https://github.com/meyer-nils/torch-fem/blob/main/CHANGELOG.md"><b>Changelog</b></a>
</p>

# torch-fem

*torch-fem* is a GPU-accelerated differentiable finite element solver for solid mechanics and heat transfer built on PyTorch. Automatic differentiation provides exact sensitivities of simulation results with respect to material parameters, geometry, loads, etc. without hand-derived adjoint formulations. It is aimed at researchers in computational mechanics who need gradients through FEM solvers for tasks such as optimization, inverse problems, and machine-learning-augmented simulation.

## Features
- **Differentiable:** exact gradients of simulation results through efficient adjoint solves, for linear and nonlinear problems alike
- **GPU-accelerated:** a linear elastic model with a million degrees of freedom solves in seconds on a single GPU
- **Broad scope:** solid mechanics and heat transfer from trusses to shells and 3D solids, including nonlinear materials and large deformations
- **Extensible:** a new hyperelastic material needs only its energy function and a new element only its shape functions, as autograd derives the rest
- **PyTorch-native:** models are plain tensors, so FEM results plug directly into optimizers and neural networks

## Installation
You may install *torch-fem* via pip with

```
pip install torch-fem[notebook]
```

The `notebook` extra adds Jupyter widgets, interactive PyVista rendering, and animation support for the example notebooks. For GPU acceleration, install PyTorch with CUDA support - see the [installation guide](https://meyer-nils.github.io/torch-fem/installation/) for details.

## Minimal example
This is a minimal example of how to use *torch-fem* to solve a very simple planar cantilever problem. 

```python
import torch
from torchfem import Planar
from torchfem.materials import IsotropicElasticityPlaneStress

torch.set_default_dtype(torch.float64)

# Material
material = IsotropicElasticityPlaneStress(E=1000.0, nu=0.3)

# Nodes and elements
nodes = torch.tensor([[0., 0.], [1., 0.], [2., 0.], [0., 1.], [1., 1.], [2., 1.]])
elements = torch.tensor([[0, 1, 4, 3], [1, 2, 5, 4]])

# Create model
cantilever = Planar(nodes, elements, material)

# Load at tip [Node_ID, DOF]
cantilever.forces[5, 1] = -1.0

# Constrained displacement at left end [Node_IDs, DOFs]
cantilever.constraints[[0, 3], :] = True

# Show model
cantilever.plot(node_markers=True, node_labels=True)
```
This creates a minimal planar FEM model:

<img alt="minimal" src="https://meyer-nils.github.io/torch-fem/images/minimal_example/minimal_example.png">

```python
# Solve for displacements u, internal forces f, stresses σ, deformation gradients F, and material states α
u, f, σ, F, α = cantilever.solve()

# Plot displacement magnitude on deformed state
cantilever.plot(u, node_property=torch.norm(u, dim=1))
```
This solves the model and plots the result:

<img alt="minimal" src="https://meyer-nils.github.io/torch-fem/images/minimal_example/minimal_example_solved.png">

To compute gradients through the FEM model, we mark the variables that require gradients. The backward pass of `solve()` is an adjoint solve via the implicit function theorem rather than a differentiation through solver iterations, as explained in the [differentiability guide](https://meyer-nils.github.io/torch-fem/differentiability/).
```python 
# Enable automatic differentiation
cantilever.thickness.requires_grad = True
u, f, _, _, _ = cantilever.solve(differentiable_parameters=cantilever.thickness)

# Compute sensitivity of compliance w.r.t. element thicknesses
compliance = torch.inner(f.ravel(), u.ravel())
torch.autograd.grad(compliance, cantilever.thickness)[0]
```
This returns the sensitivity of the compliance with respect to the thickness of each element:
```
tensor([-0.0208, -0.0053])
```
Both entries are negative, so adding material anywhere stiffens the structure, but the element at the clamped end is about four times as effective as the one at the tip.

The [getting started guide](https://meyer-nils.github.io/torch-fem/getting_started/) continues from here to a minimal topology optimization, and the [theory section](https://meyer-nils.github.io/torch-fem/theory/) summarizes the underlying mechanics and finite element formulation.

## Examples
The subdirectories `examples/basic` and `examples/optimization` contain Jupyter notebooks for trusses, planar problems, shells, and solids, from basic analyses to topology, shape, and orientation optimization. A selection is shown below, and the full set is in the [example gallery](https://meyer-nils.github.io/torch-fem/examples/).

<table>
    <tbody>
        <tr>
            <td colspan="2"><a href="https://meyer-nils.github.io/torch-fem/examples/basic/planar/plasticity.html"><picture><source media="(prefers-color-scheme: dark)" srcset="https://meyer-nils.github.io/torch-fem/images/plate_hole_plasticity_dark.png"><img src="https://meyer-nils.github.io/torch-fem/images/plate_hole_plasticity_light.png" alt="Planar plate with a hole plasticity example"></picture></a></td>
        </tr>
        <tr>
            <td colspan="2" align="center"><b>Plasticity in a plate with hole:</b> Isotropic linear hardening model for plane-stress or plane-strain.</td>
        </tr>
        <tr>
            <td colspan="2"><a href="https://meyer-nils.github.io/torch-fem/examples/basic/solid/finite_strain.html"><picture><source media="(prefers-color-scheme: dark)" srcset="https://meyer-nils.github.io/torch-fem/images/cantilever_finite_strain_dark.png"><img src="https://meyer-nils.github.io/torch-fem/images/cantilever_finite_strain_light.png" alt="Finite-strain cantilever example"></picture></a></td>
        </tr>
        <tr>
            <td colspan="2" align="center"><b>Finite strain cantilever:</b> Hyperelastic model in Total Lagrangian Formulation.</td>
        </tr>
        <tr>
            <td style="width: 50%;"><a href="https://meyer-nils.github.io/torch-fem/examples/optimization/solid/bracket.html"><picture><source media="(prefers-color-scheme: dark)" srcset="https://meyer-nils.github.io/torch-fem/images/examples/optimization/solid/bracket_dark.png"><img src="https://meyer-nils.github.io/torch-fem/images/examples/optimization/solid/bracket_light.png" alt="3D jet engine bracket topology optimization result"></picture></a></td>
            <td style="width: 50%;"><a href="https://meyer-nils.github.io/torch-fem/examples/optimization/solid/topology_thermal.html"><picture><source media="(prefers-color-scheme: dark)" srcset="https://meyer-nils.github.io/torch-fem/images/examples/optimization/solid/topology_thermal_dark.png"><img src="https://meyer-nils.github.io/torch-fem/images/examples/optimization/solid/topology_thermal_light.png" alt="3D heat sink topology optimization example"></picture></a></td>
        </tr>
        <tr>
            <td align="center"><b>Topology optimization of a jet engine bracket:</b> The optimized part is cut out of the design space at an iso-value of the density.</td>
            <td align="center"><b>Topology optimization of a 3D heat sink:</b> Conductive material is distributed in a cube with a homogeneous heat source to minimize thermal compliance.</td>
        </tr>
        <tr>
            <td style="width: 50%;"><a href="https://meyer-nils.github.io/torch-fem/examples/optimization/planar/property_fields.html"><picture><source media="(prefers-color-scheme: dark)" srcset="https://meyer-nils.github.io/torch-fem/images/examples/optimization/planar/property_fields_dark.png"><img src="https://meyer-nils.github.io/torch-fem/images/examples/optimization/planar/property_fields_light.png" alt="Property field recovery example"></picture></a></td>
            <td style="width: 50%;"><a href="https://meyer-nils.github.io/torch-fem/examples/optimization/shell/pressure_vessel.html"><picture><source media="(prefers-color-scheme: dark)" srcset="https://meyer-nils.github.io/torch-fem/images/examples/optimization/shell/pressure_vessel_dark.png"><img src="https://meyer-nils.github.io/torch-fem/images/examples/optimization/shell/pressure_vessel_light.png" alt="Pressure vessel free size optimization example"></picture></a></td>
        </tr>
        <tr>
            <td align="center"><b>Recovery of a property field:</b> A direct optimization and a neural field recover a graded elastic modulus from noisy observations of the displacement.</td>
            <td align="center"><b>Free size optimization of a pressure vessel:</b> Each element's shell thickness is a design variable and a fixed amount of material is redistributed to minimize compliance.</td>
        </tr>
    </tbody>
</table>

## Performance 
Performance is a priority concern in *torch-fem*: it is benchmarked on several CPUs and GPUs for the forward solve, the backward pass, and peak memory. The scripts in `benchmarks/` reproduce all results, and the [performance documentation](https://meyer-nils.github.io/torch-fem/performance/) reports the full set of problems and machines, including thermal and topology optimization problems from the [mosaic benchmark suite](https://github.com/pasteurlabs/mosaic) and a finite-strain hyperelastic problem.

As an example, a linear elastic cube of hexahedral elements with $N$ nodes along each edge is clamped on one face and pulled on the opposite one, and the backward pass computes the gradient of the displacement sum with respect to the nodal forces. On an NVIDIA RTX 5090 in float64, using CG with a Jacobi preconditioner that suffices for this well-conditioned problem, this takes:

|  N  |     DOFs |     Setup |   Forward |  Backward |  Peak VRAM |
| --- | -------- | --------- | --------- | --------- | ---------- |
|  20 |    24000 |    0.004s |    0.069s |    0.056s |    200.0MB |
|  30 |    81000 |    0.006s |    0.110s |    0.092s |    718.0MB |
|  40 |   192000 |    0.010s |    0.206s |    0.163s |   1352.0MB |
|  50 |   375000 |    0.017s |    0.341s |    0.293s |   2806.0MB |
|  60 |   648000 |    0.030s |    0.555s |    0.492s |   4528.0MB |
|  70 |  1029000 |    0.042s |    0.871s |    0.798s |   7382.0MB |
|  80 |  1536000 |    0.060s |    1.318s |    1.231s |  10836.0MB |
|  90 |  2187000 |    0.082s |    1.907s |    1.840s |  15798.0MB |
| 100 |  3000000 |    0.116s |    2.695s |    2.670s |  21690.0MB |

## Alternatives
*torch-fem* focuses on solid mechanics and thermal problems. It provides sensitivities through PyTorch autograd, which makes it easy to drop into optimization loops and ML pipelines. It is the natural choice if you are working in the PyTorch ecosystem. Depending on your needs, one of these FEM libraries written in Python may serve you better:

| Library | Stars | Built on | Differentiable solve | Choose it for |
|---|:---:|---|---|---|
| [Warp](https://github.com/NVIDIA/warp) | ![stars](https://img.shields.io/github/stars/NVIDIA/warp?style=flat-square) | CUDA | ✓ | GPU simulation kernels with a FEM toolkit |
| [FEniCSx](https://github.com/FEniCS/dolfinx) | ![stars](https://img.shields.io/github/stars/FEniCS/dolfinx?style=flat-square) | C++ core | via [dolfinx-adjoint](https://github.com/scientificcomputing/dolfinx-adjoint) | arbitrary weak forms at scale |
| [SfePy](https://github.com/sfepy/sfepy) | ![stars](https://img.shields.io/github/stars/sfepy/sfepy?style=flat-square) | NumPy / C | — | broad multiphysics |
| [Pynite](https://github.com/JWock82/Pynite) | ![stars](https://img.shields.io/github/stars/JWock82/Pynite?style=flat-square) | NumPy | — | frame and plate analysis for structural engineering |
| [JAX-FEM](https://github.com/deepmodeling/jax-fem) | ![stars](https://img.shields.io/github/stars/deepmodeling/jax-fem?style=flat-square) | JAX | ✓ | differentiable FEM in JAX |
| [Firedrake](https://github.com/firedrakeproject/firedrake) | ![stars](https://img.shields.io/github/stars/firedrakeproject/firedrake?style=flat-square) | PETSc | via [pyadjoint](https://github.com/dolfin-adjoint/pyadjoint) | weak forms with automated adjoints |
| [scikit-fem](https://github.com/kinnala/scikit-fem) | ![stars](https://img.shields.io/github/stars/kinnala/scikit-fem?style=flat-square) | NumPy | — | lightweight custom assembly |
| [FEALPy](https://github.com/weihuayi/fealpy) | ![stars](https://img.shields.io/github/stars/weihuayi/fealpy?style=flat-square) | NumPy | — | high-order and non-standard elements |
| [TensorMesh](https://github.com/camlab-ethz/TensorMesh) | ![stars](https://img.shields.io/github/stars/camlab-ethz/TensorMesh?style=flat-square) | PyTorch | ✓ | custom weak forms in PyTorch |
| [FElupe](https://github.com/adtzlr/felupe) | ![stars](https://img.shields.io/github/stars/adtzlr/felupe?style=flat-square) | NumPy | — | finite-strain hyperelasticity |
| [Nutils](https://github.com/evalf/nutils) | ![stars](https://img.shields.io/github/stars/evalf/nutils?style=flat-square) | NumPy | — | high-order, immersed and isogeometric methods |
| [JAX-SSO](https://github.com/GaoyuanWu/JaxSSO) | ![stars](https://img.shields.io/github/stars/GaoyuanWu/JaxSSO?style=flat-square) | JAX | ✓ | beam and shell optimization in JAX |
| [PyTorch-FEA](https://github.com/liangbright/pytorch_fea) | ![stars](https://img.shields.io/github/stars/liangbright/pytorch_fea?style=flat-square) | PyTorch | — | soft-tissue biomechanics |

Not sure which to pick? The [mosaic](https://github.com/pasteurlabs/mosaic) differentiable-physics benchmark suite compares several of these solvers on gradient accuracy and forward/adjoint performance under a common interface.

## Citing torch-fem
If you use torch-fem in your research, please cite it as follows:

```bibtex
@software{torchfem,
    author = {Meyer, Nils},
    title  = {torch-fem: GPU accelerated differentiable finite elements for solid mechanics with PyTorch},
    year   = {2026},
    version = {0.15.1},
    doi    = {10.5281/zenodo.20306384},
    url    = {https://github.com/meyer-nils/torch-fem},
}
```

## Contributing
Contributions are welcome! Please check out the [contributing guide](https://github.com/meyer-nils/torch-fem/blob/main/CONTRIBUTING.md) for the development workflow. Bug reports, feature requests, and usage questions are all welcome in the [issue tracker](https://github.com/meyer-nils/torch-fem/issues) - see the [support guide](https://github.com/meyer-nils/torch-fem/blob/main/SUPPORT.md) for what to include.
