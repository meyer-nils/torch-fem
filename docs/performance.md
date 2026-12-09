---
icon: lucide/gauge
---

# Performance

Scaling behavior of *torch-fem* on four benchmark problems across several machines. Each problem has two plots against the number of degrees of freedom: total time and peak memory. The time is the sum of three phases, recorded separately in the [result files](https://github.com/meyer-nils/torch-fem/tree/main/benchmarks/results):

1. **Setup:** mostly computing the sparsity pattern.

2. **Forward solve:** assembly and sparse linear solve.

3. **Backward pass:** reverse-mode AD through the solve via `autograd`.

Dashed lines are CPUs and solid lines GPUs. Click a machine below a plot to hide or show it. Hover over a point to see its forward and backward times as well as its solver configuration.

## Cube extension

<figure markdown="span">
![Cube extension, displacement magnitude](images/benchmark/cube_model_light.png#only-light){ width="420" }
![Cube extension, displacement magnitude](images/benchmark/cube_model_dark.png#only-dark){ width="420" }
</figure>

A cube clamped on one face and pulled on the opposite one. It is the simplest and best-conditioned problem and serves as the baseline. The backward pass differentiates the displacements with respect to the nodal forces.

- **Mesh:** linear hexahedra with $N$ nodes per edge, $3N^3$ degrees of freedom.
- **Material:** isotropic linear elasticity.

<div class="benchmark" data-problem="cube_hexa_extension"></div>

## Thermal SIMP slab

<figure markdown="span">
![Heated slab, temperature field](images/benchmark/thermal_model_light.png#only-light){ width="420" }
![Heated slab, temperature field](images/benchmark/thermal_model_dark.png#only-dark){ width="420" }
</figure>

Steady heat conduction in a slab one element thick, as in thermal topology optimization. With one unknown per node instead of three, the matrix has far fewer entries per row, which makes this the cheapest problem per degree of freedom. The backward pass computes the sensitivity of the thermal compliance to the density of every element. The problem follows the *thermal-mesh* case of the [mosaic benchmark suite](https://github.com/pasteurlabs/mosaic).

- **Mesh:** $N \times N/2$ linear hexahedra in the plane, about $N^2$ degrees of freedom.
- **Material:** isotropic conductivity, SIMP-interpolated at a uniform density of 0.5.

<div class="benchmark" data-problem="thermal_slab_simp"></div>

## SIMP cantilever

<figure markdown="span">
![SIMP cantilever, density field on the deflected beam](images/benchmark/topopt_model_light.png#only-light){ width="420" }
![SIMP cantilever, density field on the deflected beam](images/benchmark/topopt_model_dark.png#only-dark){ width="420" }
</figure>

A cantilever beam under a tip load with random densities, to worsen the problem conditioning. The backward pass computes the sensitivity of the compliance to the density of every element. The problem follows the *structural-mesh* case of the [mosaic benchmark suite](https://github.com/pasteurlabs/mosaic) and reproduces its published compliances.

- **Mesh:** $2N \times N \times N$ linear hexahedra, about $6N^3$ degrees of freedom.
- **Material:** isotropic linear elasticity, SIMP-interpolated with random densities between 0.05 and 0.95.

<div class="benchmark" data-problem="structural_cantilever_simp"></div>

## Neo-Hookean stretch

<figure markdown="span">
![Neo-Hookean stretch, displacement magnitude at a 2x stretch](images/benchmark/hyperelasticity_model_light.png#only-light){ width="420" }
![Neo-Hookean stretch, displacement magnitude at a 2x stretch](images/benchmark/hyperelasticity_model_dark.png#only-dark){ width="420" }
</figure>

A box stretched to ten times its length in 10 load steps, mirroring the [large stretch example](https://github.com/meyer-nils/torch-fem/blob/main/examples/basic/solid/large_stretch.ipynb). Each step needs several Newton iterations, each with its own assembly and linear solve, so this problem is far more expensive per degree of freedom than the linear ones. The backward pass differentiates the reaction force with respect to the material parameters, as in material calibration.

- **Mesh:** linear hexahedra, four along the stretch and $N$ nodes along each edge of the cross section, $15N^2$ degrees of freedom.
- **Material:** compressible Neo-Hookean.

<div class="benchmark" data-problem="hyperelasticity_stretch"></div>

## Reproducing the results

The scripts live in `benchmarks/` at the repository root.

**1. Run the benchmark**:

```bash
# All benchmarks on CPU (default)
python benchmarks/run.py

# Just the cube benchmark on CUDA
python benchmarks/run.py -problem cube -device cuda --label rtx5090_cuda --hardware "RTX 5090"
```

The label identifies the machine; results are written to `benchmarks/results/<problem>_<label>.json`.

**2. Update the plots**:

```bash
python benchmarks/plot.py
```

This bundles all JSON files in `benchmarks/results/` by problem into `docs/images/benchmark/results.json`, which the plots on this page read.

!!! info "Acknowledgement: NVIDIA A100 80GB on LiCCA and NVIDIA H200 on LiCCAG"
    The authors gratefully acknowledge the resources on the LiCCA and LiCCAG HPC clusters of the University of Augsburg, co-funded by the Deutsche Forschungsgemeinschaft (DFG, German Research Foundation) – Project-IDs 499211671 and 572310035.
