import pytest
import torch

from torchfem import Laminate, Shell
from torchfem.materials import (
    IsotropicConductivity2D,
    IsotropicElasticity3D,
    IsotropicElasticityPlaneStress,
    IsotropicPlasticityPlaneStress,
    OrthotropicElasticityPlaneStress,
)
from torchfem.rotations import planar_rotation


def square_plate():
    """A unit square in the z=0 plane meshed with two triangles."""
    nodes = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
        ]
    )
    elements = torch.tensor([[0, 1, 2], [0, 2, 3]])
    return nodes, elements


def cantilever_tip_displacement(shell, differentiable_parameters=None):
    """Clamp the x=0 edge, pull the x=1 edge in +z, return tip deflection."""
    constraints = torch.zeros(len(shell.nodes), 6, dtype=torch.bool)
    constraints[[0, 3]] = True  # clamp x = 0 edge (all 6 dofs)
    shell.constraints = constraints
    forces = torch.zeros(len(shell.nodes), 6)
    forces[[1, 2], 2] = 0.5  # transverse load on x = 1 edge
    shell.forces = forces
    u, _, _, _, _ = shell.solve(differentiable_parameters=differentiable_parameters)
    return u[:, 2]


def test_single_layer_matches_homogeneous():
    """A 1-layer laminate must reproduce the homogeneous shell exactly."""
    nodes, elements = square_plate()
    mat = IsotropicElasticityPlaneStress(E=70000.0, nu=0.3)
    t = 2.0

    homog = Shell(nodes, elements, mat, thickness=t)
    lam = Shell(nodes, elements, Laminate([mat], [t], [0.0]))

    u_homog = cantilever_tip_displacement(homog)
    u_lam = cantilever_tip_displacement(lam)

    assert torch.allclose(u_homog, u_lam, atol=1e-10)


def test_single_layer_mass_matches_homogeneous():
    nodes, elements = square_plate()
    mat = IsotropicElasticityPlaneStress(E=70000.0, nu=0.3, rho=2.7e-9)
    t = 1.5

    homog = Shell(nodes, elements, mat, thickness=t)
    lam = Shell(nodes, elements, Laminate([mat], [t], [0.0]))

    assert torch.allclose(homog.integrate_mass(), lam.integrate_mass(), atol=1e-12)


def test_symmetric_laminate_decouples_membrane_and_bending():
    """Symmetric stacks have no membrane-bending coupling; unsymmetric ones do.

    Validated through the assembled shell response rather than a precomputed
    coupling matrix: an in-plane stretch produces essentially no out-of-plane
    deflection for a symmetric laminate, but a clearly nonzero one for an
    unsymmetric laminate (nonzero coupling).
    """
    nodes, elements = square_plate()
    gfrp = OrthotropicElasticityPlaneStress(
        E_1=40000.0, E_2=10000.0, nu_12=0.3, G_12=5000.0, G_13=5000.0, G_23=4000.0
    )

    def out_of_plane_under_stretch(angles, thicknesses):
        layup = Laminate(
            materials=[gfrp] * len(angles),
            thicknesses=thicknesses,
            angles=angles,
        )
        plate = Shell(nodes, elements, layup)
        plate.constraints[[0, 3]] = True  # clamp x = 0 edge (all 6 dofs)
        plate.constraints[[1, 2], 0] = True  # prescribe in-plane u_x on x = 1 edge
        plate.displacements[[1, 2], 0] = 0.01
        u, _, _, _, _ = plate.solve()
        return u[:, 2].abs().max()

    uz_sym = out_of_plane_under_stretch(
        [0.0, torch.pi / 2, torch.pi / 2, 0.0], [0.25, 0.25, 0.25, 0.25]
    )
    uz_unsym = out_of_plane_under_stretch([0.0, torch.pi / 2], [0.5, 0.5])

    assert uz_sym < 1e-9
    assert uz_unsym > 1e-4


def test_rotated_ply_material_matches_ply_angle():
    """A ply at an angle shears like a rotated ply at zero angle."""
    ply = OrthotropicElasticityPlaneStress(
        E_1=40000.0, E_2=10000.0, nu_12=0.3, G_12=5000.0, G_13=5000.0, G_23=4000.0
    )
    angled = Laminate([ply], [1.0], [0.3]).vectorize(2, torch.zeros(2))
    rotated = Laminate([ply.rotate(planar_rotation(0.3))], [1.0], [0.0])
    assert torch.allclose(angled.As, rotated.vectorize(2, torch.zeros(2)).As)


def test_glare_style_laminate_solves():
    """A GLARE-style fiber-metal laminate solves and stays finite."""
    nodes, elements = square_plate()
    gfrp = OrthotropicElasticityPlaneStress(
        E_1=54000.0, E_2=9400.0, nu_12=0.33, G_12=5500.0, G_13=5500.0, G_23=3000.0
    )
    alu = IsotropicElasticityPlaneStress(E=72000.0, nu=0.33)
    layup = Laminate(
        materials=[alu, gfrp, gfrp, alu],
        thicknesses=[0.3, 0.125, 0.125, 0.3],
        angles=[0.0, 0.0, torch.pi / 2, 0.0],
    )
    plate = Shell(nodes, elements, layup)
    u = cantilever_tip_displacement(plate)
    assert torch.all(torch.isfinite(u))
    assert u.abs().max() > 0.0


def test_laminate_gradient_flows():
    """Gradients flow through a layer thickness to a displacement objective."""
    nodes, elements = square_plate()
    mat = IsotropicElasticityPlaneStress(E=70000.0, nu=0.3)
    t = torch.tensor(2.0, requires_grad=True)
    layup = Laminate([mat], [t], [0.0])
    plate = Shell(nodes, elements, layup)
    u = cantilever_tip_displacement(plate, differentiable_parameters=t)
    obj = u.abs().sum()
    obj.backward()
    assert t.grad is not None
    assert torch.isfinite(t.grad)


def test_ply_thicknesses_are_design_variables():
    """Layer thicknesses reassigned on the bound section enter the solve with
    their gradients, as a free-size optimization of the plies needs."""
    nodes, elements = square_plate()
    mat = IsotropicElasticityPlaneStress(E=70000.0, nu=0.3)
    plate = Shell(nodes, elements, Laminate([mat, mat], [1.0, 1.0], [0.0, 0.0]))
    design = torch.full((2, plate.n_elem), 1.5, requires_grad=True)
    plate.section.thicknesses[0] = 0.5 * design[0]
    plate.section.thicknesses[1] = design[1] + 0.5
    assert torch.allclose(plate.thickness, 2.75 * torch.ones(plate.n_elem))
    u = cantilever_tip_displacement(plate, differentiable_parameters=design)
    (grad,) = torch.autograd.grad(u.abs().sum(), design)
    assert torch.isfinite(grad).all() and (grad != 0.0).all()


def test_layer_angle_is_a_design_variable():
    """A layer angle reassigned on the bound section rotates its material in the
    solve, with a gradient, as an orientation optimization needs."""
    nodes, elements = square_plate()
    plate = Shell(nodes, elements, _gfrp(), thickness=1.0)
    aligned = cantilever_tip_displacement(plate)
    phi = torch.full((plate.n_elem,), torch.pi / 2, requires_grad=True)
    plate.section.angles[0] = phi
    u = cantilever_tip_displacement(plate, differentiable_parameters=phi)
    assert not torch.allclose(u, aligned)
    (grad,) = torch.autograd.grad(u.abs().sum(), phi)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0.0


def test_bound_sections_are_independent():
    """Two shells built from one laminate keep their own layers."""
    nodes, elements = square_plate()
    layup = Laminate([_gfrp()], [1.0], [0.0])
    first, second = (Shell(nodes, elements, layup) for _ in range(2))
    first.section.angles[0] = torch.tensor(0.5)
    first.section.thicknesses[0] = 2.0 * torch.ones(first.n_elem)
    assert float(layup.angles[0]) == 0.0 and float(second.section.angles[0]) == 0.0
    assert torch.all(second.section.thickness == 1.0)


def test_offset_can_be_reassigned():
    """An offset assigned after construction moves the section like one given
    to the constructor, and carries a gradient."""
    nodes, elements = square_plate()
    mat = IsotropicElasticityPlaneStress(E=70000.0, nu=0.3)
    built = Shell(nodes, elements, mat, thickness=1.0, offset=0.3)
    moved = Shell(nodes, elements, mat, thickness=1.0)
    moved.offset = 0.3
    assert torch.allclose(moved.k0(), built.k0())
    assert torch.allclose(moved.integrate_mass(), built.integrate_mass())
    offset = torch.full((moved.n_elem,), 0.3, requires_grad=True)
    moved.offset = offset
    u = cantilever_tip_displacement(moved, differentiable_parameters=offset)
    (grad,) = torch.autograd.grad(u.abs().sum(), offset)
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0.0


def test_metal_ply_plasticizes():
    """A fiber-metal laminate yields in its metal plies under in-plane stretch.

    The elastoplastic aluminium layers accumulate equivalent plastic strain and
    soften the membrane response relative to a purely elastic laminate. This
    exercises state-bearing layers integrated through the thickness during the
    analysis (no precomputed ABD).
    """
    nodes, elements = square_plate()

    sigma_y, hardening = 200.0, 1000.0
    alu = IsotropicPlasticityPlaneStress(
        E=70000.0,
        nu=0.33,
        sigma_f=lambda q: sigma_y + hardening * q,
        sigma_f_prime=lambda q: hardening * torch.ones_like(q),
    )
    alu_elastic = IsotropicElasticityPlaneStress(E=70000.0, nu=0.33)
    gfrp = OrthotropicElasticityPlaneStress(
        E_1=54000.0, E_2=9400.0, nu_12=0.33, G_12=5500.0, G_13=5500.0, G_23=3000.0
    )

    def stretch(metal):
        # Al / 0 deg GFRP / Al fiber-metal laminate
        layup = Laminate(
            materials=[metal, gfrp, metal],
            thicknesses=[0.4, 0.25, 0.4],
            angles=[0.0, 0.0, 0.0],
        )
        plate = Shell(nodes, elements, layup)
        # Clamp x = 0 edge, prescribe in-plane stretch on the x = 1 edge
        plate.constraints[[0, 3]] = True
        plate.constraints[[1, 2], 0] = True
        plate.displacements[[1, 2], 0] = 0.02  # ~2% strain, well past yield
        u, f, _, _, state = plate.solve(
            increments=torch.linspace(0.0, 1.0, 6),
            aggregate_integration_points=False,
        )
        reaction = f[[1, 2], 0].sum()
        return u, state, reaction

    u, state, reaction_plastic = stretch(alu)
    _, _, reaction_elastic = stretch(alu_elastic)

    assert torch.all(torch.isfinite(u))
    # Equivalent plastic strain accumulated in the metal plies
    assert state.abs().max() > 0.0
    # Plastic laminate carries less load than the elastic one (yield softening)
    assert reaction_plastic < reaction_elastic


def test_unsymmetric_tangent_is_consistent():
    """Adjoint gradient matches finite differences for an unsymmetric layup.

    An unsymmetric stacking sequence has a nonzero coupling matrix B, so the
    element tangent must include the membrane-bending coupling block. Without
    it the assembled stiffness is inconsistent with the internal force and the
    adjoint sensitivity (used by autograd) is wrong, which this test detects by
    comparing against a central finite difference.
    """
    nodes, elements = square_plate()
    gfrp = OrthotropicElasticityPlaneStress(
        E_1=40000.0, E_2=10000.0, nu_12=0.3, G_12=5000.0, G_13=5000.0, G_23=4000.0
    )

    def tip_objective(t_top):
        layup = Laminate(
            materials=[gfrp, gfrp],
            thicknesses=[torch.tensor(0.5), t_top],
            angles=[0.0, torch.pi / 2],
        )
        shell = Shell(nodes, elements, layup)
        u = cantilever_tip_displacement(shell, differentiable_parameters=t_top)
        return u.abs().sum()

    # Autograd gradient through the adjoint solve
    t = torch.tensor(0.5, requires_grad=True)
    obj = tip_objective(t)
    obj.backward()
    assert t.grad is not None
    g_autograd = t.grad.item()

    # Central finite difference reference
    h = 1e-4
    with torch.no_grad():
        f_plus = tip_objective(torch.tensor(0.5 + h)).item()
        f_minus = tip_objective(torch.tensor(0.5 - h)).item()
    g_fd = (f_plus - f_minus) / (2.0 * h)

    assert abs(g_autograd - g_fd) <= 1e-4 * abs(g_fd)


def _anisotropic_shell(nodes, elements, orientation=None):
    mat = OrthotropicElasticityPlaneStress(
        E_1=130000.0, E_2=8000.0, nu_12=0.3, G_12=4000.0, G_13=4000.0, G_23=3000.0
    )
    return Shell(
        nodes,
        elements,
        mat,
        thickness=1.0,
        transverse_G=[4000.0, 3000.0],
        orientation=orientation,
    )


def test_shell_orientation_node_ordering_invariant():
    """A global material orientation makes anisotropic shell results independent
    of the per-element node ordering.

    The element material frame is built from the global ``orientation`` projected
    onto each element, not from the first edge, so cyclically permuting the nodes
    of every element must not change the solution.
    """
    nodes, elements = square_plate()
    u0 = cantilever_tip_displacement(_anisotropic_shell(nodes, elements))
    u1 = cantilever_tip_displacement(_anisotropic_shell(nodes, elements[:, [1, 2, 0]]))
    assert torch.allclose(u0, u1, atol=1e-10)


def test_shell_orientation_rotates_response():
    """The orientation argument rotates the anisotropic stiffness, and passing
    the stiff axis along x vs y changes the bending response."""
    nodes, elements = square_plate()
    u_x = cantilever_tip_displacement(
        _anisotropic_shell(nodes, elements, orientation=torch.tensor([1.0, 0.0, 0.0]))
    )
    u_y = cantilever_tip_displacement(
        _anisotropic_shell(nodes, elements, orientation=torch.tensor([0.0, 1.0, 0.0]))
    )
    assert not torch.allclose(u_x, u_y, atol=1e-6)
    # A per-element orientation tensor is also accepted and matches the shared one
    per_elem = torch.tensor([1.0, 0.0, 0.0]).expand(len(elements), 3)
    u_pe = cantilever_tip_displacement(
        _anisotropic_shell(nodes, elements, orientation=per_elem)
    )
    assert torch.allclose(u_x, u_pe, atol=1e-12)


def test_laminate_is_section_not_material():
    """A shell stores its laminate as the section and carries no material of its
    own, a homogeneous one as a section of a single layer."""
    nodes, elements = square_plate()
    gfrp = OrthotropicElasticityPlaneStress(
        E_1=40000.0, E_2=10000.0, nu_12=0.3, G_12=5000.0, G_13=5000.0, G_23=4000.0
    )
    layered = Shell(nodes, elements, Laminate([gfrp], [1.0], [0.0]))
    assert layered.material is None
    assert isinstance(layered.section, Laminate)
    assert layered.n_state == 0  # provided via the section

    homogeneous = Shell(
        nodes,
        elements,
        IsotropicElasticityPlaneStress(E=70000.0, nu=0.3),
        thickness=1.0,
    )
    assert isinstance(homogeneous.section, Laminate)
    assert homogeneous.section.n_layers == 1
    assert homogeneous.material is None


def _gfrp():
    return OrthotropicElasticityPlaneStress(
        E_1=40000.0, E_2=10000.0, nu_12=0.3, G_12=5000.0, G_13=5000.0, G_23=4000.0
    )


def _uz_under_inplane_stretch(layup, offset: torch.Tensor | float = 0.0, **kwargs):
    """Tip out-of-plane deflection of a clamped plate under in-plane stretch."""
    nodes, elements = square_plate()
    plate = Shell(nodes, elements, layup, offset=offset, **kwargs)
    plate.constraints[[0, 3]] = True  # clamp x = 0 edge (all 6 dofs)
    plate.constraints[[1, 2], 0] = True  # prescribe in-plane u_x on x = 1 edge
    plate.displacements[[1, 2], 0] = 0.01
    u, _, _, _, _ = plate.solve()
    return u[:, 2]


def test_offset_induces_membrane_bending_coupling():
    """An offset shifts the stations, so an in-plane stretch bends the plate.

    A single-layer laminate has no membrane-bending coupling when centered, but
    offsetting the reference surface to the top vs. the bottom produces
    out-of-plane deflections of equal magnitude and opposite sign.
    """
    layup = Laminate([_gfrp()], [1.0], [0.0])
    uz0 = _uz_under_inplane_stretch(layup, offset=0.0)
    uz_top = _uz_under_inplane_stretch(layup, offset=0.5)
    uz_bot = _uz_under_inplane_stretch(layup, offset=-0.5)

    assert uz0.abs().max() < 1e-9
    assert uz_top.abs().max() > 1e-5
    assert torch.allclose(uz_top, -uz_bot, atol=1e-9)

    # `+0.5` puts the reference surface on the top face, so the section hangs
    # below it and stretching the reference plane arches the plate downwards.
    assert uz_top.max() <= 0.0


def test_offset_couples_a_homogeneous_shell():
    """The offset lives on the shell, so a homogeneous section couples too."""
    material = IsotropicElasticityPlaneStress(E=70000.0, nu=0.3)
    uz0 = _uz_under_inplane_stretch(material, 0.0, thickness=1.0)
    uz_top = _uz_under_inplane_stretch(material, 0.5, thickness=1.0)
    uz_bot = _uz_under_inplane_stretch(material, -0.5, thickness=1.0)

    assert uz0.abs().max() < 1e-9
    assert uz_top.abs().max() > 1e-5
    assert torch.allclose(uz_top, -uz_bot, atol=1e-9)

    # `+0.5` puts the reference surface on the top face, so the section hangs
    # below it and stretching the reference plane arches the plate downwards.
    assert uz_top.max() <= 0.0


def test_symmetric_expands_to_full_stack():
    """`symmetric=True` mirrors the half-stack into the full laminate."""
    gfrp = _gfrp()
    half = Laminate([gfrp, gfrp], [0.25, 0.25], [0.0, torch.pi / 2], symmetric=True)
    full = Laminate([gfrp] * 4, [0.25] * 4, [0.0, torch.pi / 2, torch.pi / 2, 0.0])

    assert half.n_layers == 4
    u_half = cantilever_tip_displacement(Shell(*square_plate(), half))
    u_full = cantilever_tip_displacement(Shell(*square_plate(), full))
    assert torch.allclose(u_half, u_full, atol=1e-12)


def test_symmetric_accepts_tensor_inputs():
    """`symmetric=True` mirrors tensor thicknesses and angles, not just lists."""
    gfrp = _gfrp()
    lam = Laminate(
        [gfrp, gfrp],
        torch.tensor([0.3, 0.125]),
        torch.tensor([0.0, torch.pi / 2]),
        symmetric=True,
    )

    assert lam.n_layers == 4
    assert [round(float(torch.rad2deg(a))) for a in lam.angles] == [0, 90, 90, 0]
    assert [float(t) for t in lam.thicknesses] == [0.3, 0.125, 0.125, 0.3]


def test_symmetric_offset_recouples():
    """A symmetric stack is decoupled; offsetting it restores the coupling."""
    gfrp = _gfrp()
    stack = Laminate([gfrp, gfrp], [0.25, 0.25], [0.0, torch.pi / 2], symmetric=True)

    assert _uz_under_inplane_stretch(stack).abs().max() < 1e-9
    assert _uz_under_inplane_stretch(stack, offset=0.3).abs().max() > 1e-5


def test_the_tangent_symmetry_of_a_laminate_follows_its_layers():
    """A shell asks its section, not the material the base class holds."""
    nodes, elements = square_plate()
    mat = IsotropicElasticityPlaneStress(E=70000.0, nu=0.3)
    lam = Shell(nodes, elements, Laminate([mat, mat], [1.0, 1.0], [0.0, 90.0]))

    assert lam.material is None
    assert lam.symmetric_tangent is True

    # A layer without major symmetry carries through to the shell
    assert lam.section is not None
    lam.section.materials[1].symmetric_tangent = False
    assert lam.symmetric_tangent is False


@pytest.mark.parametrize(
    "material",
    [IsotropicElasticity3D(70000.0, 0.3), IsotropicConductivity2D(400.0)],
    ids=["wrong dimension", "wrong physics"],
)
def test_laminate_rejects_an_incompatible_layer(material):
    """A shell hands its laminate to `Shell.section`, past the check in `FEM`."""
    with pytest.raises(ValueError, match="must be a 2D mechanics material"):
        Laminate([material], [1.0], [0.0])
