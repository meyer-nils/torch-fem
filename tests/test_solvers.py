"""Every analysis type on every mechanics model, checked against dense references."""

import pytest
import scipy.linalg
import torch
from torch import Tensor

from torchfem import Axisymmetric, Planar, Shell, Solid, Truss
from torchfem.base import Mechanics
from torchfem.materials import (
    IsotropicElasticity1D,
    IsotropicElasticity3D,
    IsotropicElasticityPlaneStress,
)
from torchfem.mesh import cube_hexa, rect_quad, rect_tri

E, NU, RHO = 1000.0, 0.3, 2.0


def _truss() -> Truss:
    x = torch.linspace(0.0, 1.0, 7)
    nodes = torch.stack([x, torch.zeros_like(x)], dim=1)
    elements = torch.stack([torch.arange(6), torch.arange(1, 7)], dim=1)
    model = Truss(nodes, elements, IsotropicElasticity1D(E=E, rho=RHO))
    model.constraints[0, :] = True
    model.constraints[:, 1] = True
    model.forces[-1, 0] = 1.0
    return model


def _planar() -> Planar:
    nodes, elements = rect_quad(5, 4, 1.0, 0.5)
    material = IsotropicElasticityPlaneStress(E=E, nu=NU, rho=RHO)
    model = Planar(nodes, elements, material)
    model.constraints[nodes[:, 0] == 0.0, :] = True
    model.forces[-1, 1] = 1.0
    return model


def _axisymmetric() -> Axisymmetric:
    nodes, elements = rect_quad(5, 4, 1.0, 0.5)
    nodes[:, 0] += 1.0
    material = IsotropicElasticity3D(E=E, nu=NU, rho=RHO)
    model = Axisymmetric(nodes, elements, material)
    model.constraints[nodes[:, 1] == 0.0, :] = True
    model.forces[-1, 0] = 1.0
    return model


def _shell() -> Shell:
    nodes, elements = rect_tri(5, 4, 1.0, 0.5)
    nodes = torch.cat([nodes, torch.zeros(len(nodes), 1)], dim=1)
    material = IsotropicElasticityPlaneStress(E=E, nu=NU, rho=RHO)
    model = Shell(nodes, elements, material, thickness=0.05)
    model.constraints[nodes[:, 0] == 0.0, :] = True
    model.forces[-1, 2] = 0.01
    return model


def _solid() -> Solid:
    nodes, elements = cube_hexa(3, 3, 3, 1.0, 1.0, 1.0)
    model = Solid(nodes, elements, IsotropicElasticity3D(E=E, nu=NU, rho=RHO))
    model.constraints[nodes[:, 2] == 0.0, :] = True
    model.forces[-1, 0] = 1.0
    return model


MODELS = [_truss, _planar, _axisymmetric, _shell, _solid]
each_model = pytest.mark.parametrize("build", MODELS, ids=lambda f: f.__name__[1:])


def _dense(model: Mechanics) -> tuple[Tensor, Tensor, Tensor]:
    """Mask of the free DOFs with the dense stiffness and mass matrix on them."""
    free = ~model.constraints.ravel()
    con = torch.nonzero(model.constraints.ravel()).ravel()
    K = model.assemble_matrix(model.k0(), con).to_dense()[free][:, free]
    M = model.assemble_matrix(model.integrate_mass(), con).to_dense()[free][:, free]
    return free, K, M


@each_model
def test_modes_match_the_dense_eigenvalues(build):
    model = build()
    _, K, M = _dense(model)
    reference = scipy.linalg.eigh(K.numpy(), M.numpy(), eigvals_only=True)[:3]

    omega_sq, _ = model.solve_modes(3)

    assert torch.allclose(omega_sq, torch.tensor(reference), rtol=1e-8)


def test_mode_gradients_scale_with_stiffness_and_density():
    """ω² is proportional to E/ρ, so dω²/dE = ω²/E and dω²/dρ = -ω²/ρ."""
    E_, rho = torch.tensor(E, requires_grad=True), torch.tensor(RHO, requires_grad=True)
    nodes, elements = rect_quad(5, 3, 2.0, 1.0)
    material = IsotropicElasticityPlaneStress(E=E_, nu=NU, rho=rho)
    model = Planar(nodes, elements, material)
    model.constraints[nodes[:, 0] == 0.0] = True

    omega_sq, _ = model.solve_modes(3)

    for value in omega_sq:
        dE, drho = torch.autograd.grad(value, (E_, rho), retain_graph=True)
        assert torch.isclose(dE, value / E, rtol=1e-8)
        assert torch.isclose(drho, -value / RHO, rtol=1e-8)


@each_model
def test_harmonic_response_matches_the_dense_complex_solve(build):
    model = build()
    free, K, M = _dense(model)
    alpha, beta, eta = 0.1, 1e-4, 0.03

    # Static, below and above the first natural frequency
    omega_1 = scipy.linalg.eigh(K.numpy(), M.numpy(), eigvals_only=True)[0] ** 0.5
    omega = torch.tensor([0.0, 0.6, 1.7]) * omega_1
    u = model.solve_harmonic(omega, loss_factor=eta, rayleigh=(alpha, beta))

    f = model.forces.ravel()[free].to(torch.complex128)
    for u_i, w in zip(u, omega):
        Z = K - w**2 * M + 1j * (w * (alpha * M + beta * K) + eta * K)
        assert torch.allclose(u_i.ravel()[free], torch.linalg.solve(Z, f), rtol=1e-8)


@each_model
def test_harmonic_response_at_zero_frequency_is_the_static_solution(build):
    model = build()
    u_static = model.solve()[0]

    u = model.solve_harmonic(torch.tensor(0.0))

    assert torch.allclose(u.real, u_static, rtol=1e-8, atol=1e-14)
    assert torch.all(u.imag == 0.0)


@each_model
def test_arc_length_follows_the_static_solution_of_a_linear_model(build):
    model = build()
    u_static = model.solve()[0]

    u, _, _, _, _, lam = model.solve_arc_length(0.25, 4)

    assert torch.isclose(lam[-1], torch.tensor(1.0))
    assert torch.allclose(u, lam[:, None, None] * u_static, rtol=1e-8, atol=1e-14)


def test_arc_length_raises_without_forces():
    model = _planar()
    model.forces[:] = 0.0

    with pytest.raises(ValueError, match="non-zero forces"):
        model.solve_arc_length(0.25, 4)
