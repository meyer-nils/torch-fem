import pytest
import torch

from torchfem.homogenization import (
    IBOF_closure,
    compute_orientation_average,
    symm,
    tandon_weng_homogenization,
)
from torchfem.materials import IsotropicElasticity3D, OrthotropicElasticity3D

ISOTROPIC = torch.eye(3) / 3.0
ALIGNED = torch.diag(torch.tensor([1.0, 0.0, 0.0]))


def _matrix():
    return IsotropicElasticity3D(3500.0, 0.35)


def _fiber():
    return IsotropicElasticity3D(72000.0, 0.2)


class TestSymm:
    def test_symmetrizing_twice_changes_nothing(self):
        A4 = torch.randn(2, 3, 3, 3, 3)
        assert torch.allclose(symm(symm(A4)), symm(A4), atol=1e-12)

    def test_output_has_full_index_symmetry(self):
        result = symm(torch.randn(2, 3, 3, 3, 3))
        # Averaging over all 24 permutations, so any of them leaves it alone
        assert torch.allclose(result, result.permute(0, 2, 1, 3, 4), atol=1e-10)
        assert torch.allclose(result, result.permute(0, 3, 4, 1, 2), atol=1e-10)

    def test_unbatched_and_multibatched(self):
        A4 = torch.randn(3, 3, 3, 3)
        single = symm(A4)
        assert single.shape == (3, 3, 3, 3)
        assert torch.allclose(single, symm(A4.unsqueeze(0))[0], atol=1e-12)

        A4_nd = torch.randn(2, 3, 3, 3, 3, 3)
        multi = symm(A4_nd)
        assert multi.shape == (2, 3, 3, 3, 3, 3)
        assert torch.allclose(
            multi.reshape(6, 3, 3, 3, 3), symm(A4_nd.reshape(6, 3, 3, 3, 3)), atol=1e-12
        )


class TestIBOFClosure:
    @pytest.mark.parametrize("A2", [ISOTROPIC, ALIGNED], ids=["isotropic", "aligned"])
    def test_contracts_back_to_the_second_order_tensor(self, A2):
        """A4_ijkk = A2_ij, since the closure averages the same distribution."""
        batched = A2.unsqueeze(0)
        A4 = IBOF_closure(batched)
        assert A4.shape == (1, 3, 3, 3, 3)
        assert torch.allclose(torch.einsum("nijkk->nij", A4), batched, atol=1e-10)

    def test_unbatched(self):
        A4 = IBOF_closure(ISOTROPIC)
        assert A4.shape == (3, 3, 3, 3)
        assert torch.allclose(torch.einsum("ijkk->ij", A4), ISOTROPIC, atol=1e-10)

    def test_batched(self):
        A2 = ISOTROPIC.expand(4, 3, 3)
        assert IBOF_closure(A2).shape == (4, 3, 3, 3, 3)
        A2_nd = ISOTROPIC.expand(2, 3, 3, 3)
        assert IBOF_closure(A2_nd).shape == (2, 3, 3, 3, 3, 3)


def _isotropic():
    E = 1000.0
    nu = 0.3
    G = E / (2 * (1 + nu))
    return OrthotropicElasticity3D(E, E, E, nu, nu, nu, G, G, G)


class TestComputeOrientationAverage:
    def test_an_isotropic_stiffness_is_unchanged_by_any_orientation(self):
        """Averaging rotations of an isotropic tensor gives it back."""
        mat = _isotropic()
        A2 = ISOTROPIC.unsqueeze(0)
        averaged = compute_orientation_average(mat, A2, IBOF_closure(A2))
        assert torch.allclose(averaged.C[0], mat.C, atol=1e-10)

    def test_batched(self):
        mat = _isotropic()
        A2 = ISOTROPIC.expand(3, 3, 3)
        averaged = compute_orientation_average(mat, A2, IBOF_closure(A2))
        assert averaged.C.shape == (3, 3, 3, 3, 3)
        assert averaged.rho.shape == (3,)
        assert mat.C.shape == (3, 3, 3, 3)

    def test_a_vectorized_material_is_not_modified(self):
        mat = tandon_weng_homogenization(_matrix(), _fiber(), a=20.0, volfrac=0.3)
        mat = mat.vectorize(1)
        C = mat.C.clone()
        A2 = ISOTROPIC.unsqueeze(0)
        averaged = compute_orientation_average(mat, A2, IBOF_closure(A2))
        assert not torch.allclose(averaged.C, C)
        assert torch.equal(mat.C, C)


class TestTandonWengHomogenization:
    def test_fibers_stiffen_along_their_axis(self):
        result = tandon_weng_homogenization(_matrix(), _fiber(), a=20.0, volfrac=0.3)
        assert result.C.shape == (3, 3, 3, 3)
        E_1 = 1 / result.S[0, 0]
        E_2 = 1 / result.S[1, 1]
        E_3 = 1 / result.S[2, 2]
        # Slender fibers carry the load, so E_1 rises well above the matrix
        assert E_1 > 3500.0
        # ... while the transverse directions stay far softer and equal
        assert E_2 < E_1
        assert torch.allclose(E_2, E_3)

    def test_a_vanishing_fiber_fraction_returns_the_matrix(self):
        result = tandon_weng_homogenization(_matrix(), _fiber(), a=20.0, volfrac=0.0)
        S = result.S
        assert torch.allclose(1 / S[0, 0], torch.tensor(3500.0), rtol=1e-6)
        assert torch.allclose(-S[0, 1] / S[0, 0], torch.tensor(0.35), rtol=1e-6)
