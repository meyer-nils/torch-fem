import math

import pytest
import torch

from torchfem import PlanarHeat, SolidHeat, TrussHeat
from torchfem.materials import (
    IsotropicConductivity1D,
    IsotropicConductivity2D,
    IsotropicConductivity3D,
)
from torchfem.mesh import cube_hexa, rect_quad
from torchfem.sparse import ConvergenceError


def _build_heated_plate() -> PlanarHeat:
    material = IsotropicConductivity2D(kappa=400.0, rho=1.0e5)
    model = PlanarHeat(*rect_quad(5, 5, 1.0, 1.0), material)
    west = torch.isclose(model.nodes[:, 0], model.nodes[:, 0].min())
    east = torch.isclose(model.nodes[:, 0], model.nodes[:, 0].max())
    model.constraints[west | east] = True
    model.temperatures[west, 0] = 5.0
    model.temperatures[east, 0] = 20.0
    return model


def test_time_integration_returns_one_result_per_output_time():
    model = _build_heated_plate()
    t_output = torch.tensor([0.0, 6.0, 12.0, 18.0, 24.0])

    temp, rfl, flux, grad, state = model.time_integration(t_output, delta_t=1.0)

    for result in (temp, rfl, flux, grad, state):
        assert result.shape[0] == len(t_output)


def test_time_integration_single_output_time_keeps_time_axis():
    model = _build_heated_plate()

    temp, _, flux, grad, _ = model.time_integration(torch.tensor([10.0]), delta_t=1.0)

    # A bare squeeze() would collapse the length-1 time axis here.
    assert temp.shape[0] == 1
    assert flux.shape[0] == 1
    assert grad.shape[0] == 1


def test_time_integration_sparse_output_matches_dense_output():
    """Requesting fewer output times must not change the internal time stepping."""
    model = _build_heated_plate()
    delta_t = 0.1

    dense_times = torch.arange(0.0, 10.0 + delta_t, delta_t)
    dense, *_ = model.time_integration(dense_times, delta_t)

    sparse_times = torch.tensor([0.0, 2.5, 5.0, 10.0])
    sparse, *_ = model.time_integration(sparse_times, delta_t)

    rows = torch.searchsorted(dense_times.contiguous(), sparse_times)
    assert torch.allclose(sparse, dense[rows], atol=1e-9)


def test_time_integration_delta_t_controls_accuracy_independently_of_t_output():
    """delta_t must drive the internal stepping even for identical output times."""
    model = _build_heated_plate()
    t_output = torch.tensor([0.0, 1.0])

    reference, *_ = model.time_integration(t_output, delta_t=0.005)
    coarse, *_ = model.time_integration(t_output, delta_t=99.0)  # clamped to one step
    fine, *_ = model.time_integration(t_output, delta_t=0.05)

    error_coarse = (coarse[-1] - reference[-1]).abs().max()
    error_fine = (fine[-1] - reference[-1]).abs().max()

    assert error_fine < error_coarse


def test_time_integration_starts_from_equilibrium_when_output_starts_late():
    model = _build_heated_plate()
    delta_t = 0.5

    full, *_ = model.time_integration(
        torch.arange(0.0, 10.0 + delta_t, delta_t), delta_t
    )
    late, *_ = model.time_integration(torch.tensor([5.0, 10.0]), delta_t)

    # Integration always starts at t=0, even if t=0 is not requested as output.
    assert torch.allclose(late, full[torch.tensor([10, 20])], atol=1e-9)


@pytest.mark.parametrize(
    "t_output",
    [
        torch.tensor([]),
        torch.tensor([-1.0, 1.0]),
        torch.tensor([1.0, 0.5]),
        torch.tensor([1.0, 1.0]),
    ],
)
def test_time_integration_rejects_invalid_output_times(t_output):
    model = _build_heated_plate()

    with pytest.raises(ValueError):
        model.time_integration(t_output, delta_t=0.5)


def test_time_integration_converges_to_the_static_solution():
    """An applied heat flux must drive the same steady state as `solve(...)`."""
    material = IsotropicConductivity2D(kappa=1.0, rho=1.0)
    model = PlanarHeat(*rect_quad(6, 6, 1.0, 1.0), material)
    west = torch.isclose(model.nodes[:, 0], model.nodes[:, 0].min())
    east = torch.isclose(model.nodes[:, 0], model.nodes[:, 0].max())
    model.constraints[west] = True
    model.heat_flux[east, 0] = 1.0

    static, *_ = model.solve()
    transient, *_ = model.time_integration(torch.tensor([0.0, 2000.0]), delta_t=1.0)

    assert torch.allclose(transient[-1], static, atol=1e-6)


def _slab_temperature(x: float, t: float, length: float, hot: float, alpha: float):
    """Fourier series for a slab held at 0 and suddenly heated to `hot` at x=length."""
    series = hot * x / length
    for n in range(1, 200):
        series += (
            (2.0 * hot / math.pi)
            * ((-1) ** n / n)
            * math.sin(n * math.pi * x / length)
            * math.exp(-alpha * (n * math.pi / length) ** 2 * t)
        )
    return series


def test_time_integration_matches_the_analytical_slab_solution():
    """Pins the time discretization against a transient reference.

    The steady state is reached whatever weight the trapezoidal rule carries, so
    only a solution on the way there tells the integration is second order.
    """
    length, hot, kappa, rho = 1.0, 100.0, 1.0, 1.0
    material = IsotropicConductivity2D(kappa=kappa, rho=rho)
    # Insulated along y by the absence of a flux, so the plate conducts in x alone.
    slab = PlanarHeat(*rect_quad(21, 3, length, 0.2), material)
    west = torch.isclose(slab.nodes[:, 0], slab.nodes[:, 0].min())
    east = torch.isclose(slab.nodes[:, 0], slab.nodes[:, 0].max())
    slab.constraints[west | east] = True
    slab.temperatures[east, 0] = hot

    t_end = 0.05
    temperature, _, _, _, _ = slab.time_integration(
        torch.tensor([0.0, t_end]), delta_t=0.002
    )

    row = torch.isclose(slab.nodes[:, 1], slab.nodes[:, 1].median())
    exact = torch.tensor(
        [
            _slab_temperature(float(x), t_end, length, hot, kappa / rho)
            for x in slab.nodes[row, 0]
        ]
    )
    assert (temperature[-1].ravel()[row] - exact).abs().max() < 0.005 * hot


def test_alternating_temperature_decays():
    """The shortest wave of an insulated bar is an eigenvector of M and K."""
    n, dt = 10, 0.01
    nodes = torch.stack([torch.linspace(0.0, 1.0, n + 1), torch.zeros(n + 1)], dim=1)
    elements = torch.stack([torch.arange(n), torch.arange(1, n + 1)], dim=1)
    bar = TrussHeat(nodes, elements, IsotropicConductivity1D(kappa=1.0, rho=1.0))
    initial = 100.0 * (-1.0) ** torch.arange(n + 1)
    bar.temperatures[:, 0] = initial

    temperature, *_ = bar.time_integration(torch.tensor([dt, 10 * dt]), delta_t=dt)

    # Decay rate 12 kappa / (rho h^2), stepped with the trapezoidal rule
    rate = 12.0 * n**2
    factor = (1 - rate * dt / 2) / (1 + rate * dt / 2)
    assert torch.allclose(temperature[0, :, 0], factor * initial)
    assert torch.allclose(temperature[1, :, 0], factor**10 * initial)


def test_gradients_need_no_declaration():
    """Initial temperature and material get their gradient without being declared."""

    def end_temperature(kappa, scale):
        nodes, elements = rect_quad(6, 3, 1.0, 0.4)
        bar = PlanarHeat(nodes, elements, IsotropicConductivity2D(kappa, rho=1.0))
        bar.temperatures = scale * (1.0 + nodes[:, :1]) ** 2
        temperature, *_ = bar.time_integration(torch.tensor([0.1]), 0.05)
        return temperature[-1].mean()

    x = torch.tensor([1.0, 1.0], requires_grad=True)
    gradient = torch.autograd.grad(end_temperature(*x), x)[0]
    for i, step in enumerate(1e-6 * torch.eye(2)):
        with torch.no_grad():
            central = end_temperature(*(x + step)) - end_temperature(*(x - step))
        assert torch.isclose(gradient[i], central / 2e-6, rtol=1e-6, atol=1e-9)


def test_convection_matches_the_lumped_capacitance_solution():
    """A body of negligible thermal resistance cools exponentially to ambient."""
    h, rho, T0, T_inf = 3.0, 50.0, 100.0, 20.0
    material = IsotropicConductivity3D(kappa=1.0e4, rho=rho)
    cube = SolidHeat(*cube_hexa(3, 3, 3, 1.0, 1.0, 1.0), material)
    cube.temperatures[:] = T0
    cube.convection(torch.ones(cube.n_nod, dtype=torch.bool), h, T_inf)

    times = torch.tensor([0.0, 0.5, 1.0])
    temperature, _, _, _, _ = cube.time_integration(times, delta_t=0.01)

    # Unit cube, so the surface is 6 and the volume 1
    exact = T_inf + (T0 - T_inf) * torch.exp(-h * 6.0 * times / rho)
    assert torch.allclose(temperature.mean(dim=(1, 2)), exact, atol=0.1)


def test_time_integration_raises_for_a_residual_that_is_not_finite():
    model = _build_heated_plate()
    model.heat_flux[12, 0] = float("nan")

    with pytest.raises(ConvergenceError):
        model.time_integration(torch.tensor([0.0, 1.0]), delta_t=1.0, max_iter=5)


def test_time_integration_does_not_freeze_at_a_small_time_step():
    def midpoint(temperature: float) -> float:
        material = IsotropicConductivity2D(kappa=1.0, rho=1.0)
        model = PlanarHeat(*rect_quad(21, 3, 1.0, 0.1), material)
        west = model.nodes[:, 0] == 0.0
        model.constraints[west] = True
        model.temperatures[west, 0] = temperature
        temp = model.time_integration(torch.tensor([0.0, 0.05]), delta_t=1e-3)[0]
        return float(temp[-1, model.nodes[:, 0] == 0.5].mean()) / temperature

    assert midpoint(1e-5) == pytest.approx(midpoint(100.0))
