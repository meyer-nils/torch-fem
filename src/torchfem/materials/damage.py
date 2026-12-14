from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import torch
from torch import Tensor

from .elasticity import (
    IsotropicElasticity1D,
    IsotropicElasticity3D,
    IsotropicElasticityPlaneStrain,
    IsotropicElasticityPlaneStress,
)


class IsotropicDamage3D(IsotropicElasticity3D):
    """Isotropic damage material model in 3D.

    This class extends `IsotropicElasticity3D` to incorporate isotropic damage
    with a scalar damage variable $D \\in [0, 1]$.

    Args:
        E (Tensor | float): Young's modulus.
            *Shape:* `()` for a scalar or `(N,)` for a batch of materials.
        nu (Tensor | float): Poisson's ratio.
            *Shape:* `()` for a scalar or `(N,)` for a batch of materials.
        d (Callable): Damage evolution function $D(\\kappa, l_c)$.
        d_prime (Callable): Derivative of the damage evolution
            $D'(\\kappa, l_c)$.
        eq_strain (Literal["rankine", "mises"]): Type of equivalent strain
            measure used for damage driving.
        rho (Tensor | float): Mass density. Default is `1.0`.

    Notes:
        - Small-strain assumption.
        - Two internal state variables (``n_state = 2``):
          $\\kappa$ (damage driving variable) and $D$ (damage variable).
        - Supports batched/vectorized material parameters.
        - $\\kappa$ never decreases, so ``"rankine"`` damages in tension alone,
          while ``"mises"`` also damages in shear and compression.

    Info: Isotropic damage model
        The stress is degraded by a scalar damage variable $D$ as

        $$
            \\pmb{\\sigma} = (1 - D) \\, \\mathbb{C} : \\pmb{\\varepsilon}
        $$

        where $\\mathbb{C}$ is the undamaged elastic stiffness tensor.

        The damage is driven by an equivalent strain measure
        $\\tilde{\\varepsilon}$. For ``eq_strain="rankine"``, this is the
        principal strain largest in magnitude. For ``eq_strain="mises"``, it is
        the von Mises strain of the deviatoric part
        $\\pmb{e} = \\pmb{\\varepsilon} - \\frac{1}{3}
        \\mathrm{tr}(\\pmb{\\varepsilon}) \\pmb{I}$,

        $$
            \\tilde{\\varepsilon} = \\frac{1}{1 + \\nu}
                \\sqrt{\\frac{3}{2} \\pmb{e} : \\pmb{e}},
        $$

        scaled to coincide with the axial strain of a uniaxial tension. It is
        never negative and ignores the hydrostatic part, so it drives damage in
        shear, where ``"rankine"`` may report a compressive principal strain
        that leaves $\\kappa$ untouched. The reduced models evaluate it on the
        full strain tensor that their kinematics imply.

        The history variable $\\kappa$ tracks the maximum equivalent strain
        ever reached:

        $$
            \\kappa_{n+1} = \\max(\\kappa_n,\\, \\tilde{\\varepsilon}_{n+1})
        $$

        and the damage evolves irreversibly as $D = d(\\kappa, l_c)$, where
        the characteristic length $l_c$ is used for fracture energy
        regularization.
    """

    symmetric_tangent = False
    n_state = 2

    def __init__(
        self,
        E: float | Tensor,
        nu: float | Tensor,
        d: Callable,
        d_prime: Callable,
        eq_strain: Literal["rankine", "mises"],
        rho: float | Tensor = 1.0,
    ):
        super().__init__(E, nu, rho)
        self.d = d
        self.d_prime = d_prime
        self.eq_strain: Literal["rankine", "mises"] = eq_strain

    def step(
        self,
        H_inc: Tensor,
        F: Tensor,
        stress: Tensor,
        state: Tensor,
        de0: Tensor,
        cl: Tensor,
        iter: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Performs a strain increment with the isotropic damage model.

        The stress is computed as
        $\\pmb{\\sigma} = (1 - D) \\, \\mathbb{C} : \\pmb{\\varepsilon}$
        and the algorithmic tangent stiffness is

        $$
            C^{\\text{alg}}_{ijkl} = (1 - D)  C_{ijkl}
                - D'(\\kappa, l_c) \\, \\sigma^{\\text{trial}}_{ij} \\,
                  \\frac{\\partial \\tilde{\\varepsilon}}
                        {\\partial \\varepsilon_{kl}}
        $$

        where the gradient of the equivalent strain is $n_k n_l$ over the
        direction $\\mathbf{n}$ of the damage-driving principal strain for
        ``"rankine"``, and $\\frac{3}{2} e_{kl} / ((1 + \\nu)
        \\sqrt{\\frac{3}{2} \\pmb{e} : \\pmb{e}})$ for ``"mises"``.

        Args:
            H_inc (Tensor): Incremental displacement gradient.
                *Shape:* `(..., 3, 3)`, where `...` represents batch dimensions.
            F (Tensor): Current deformation gradient.
                *Shape:* `(..., 3, 3)`, same as `H_inc`.
            stress (Tensor): Current Cauchy stress tensor.
                *Shape:* `(..., 3, 3)`.
            state (Tensor): Internal state variables, here $\\kappa$ and $D$.
                *Shape:* `(..., 2)`.
            de0 (Tensor): External small strain increment (e.g., thermal).
                *Shape:* `(..., 3, 3)`.
            cl (Tensor): Characteristic lengths.
                *Shape:* `(...)`.
            iter (int): Newton iteration.

        Returns:
            stress_new (Tensor): Updated Cauchy stress tensor.
                *Shape:* `(..., 3, 3)`.
            state_new (Tensor): Updated internal state.
                *Shape:* same as `state`.
            ddsdde (Tensor): Algorithmic tangent stiffness tensor.
                *Shape:* `(..., 3, 3, 3, 3)`.
        """
        # Compute total strain
        H_new = (F - torch.eye(H_inc.shape[-1])) + H_inc
        eps_new = 0.5 * (H_new.transpose(-1, -2) + H_new)

        # Extract state variables
        kappa = state[..., 0]
        D = state[..., 1]

        # Initialize solution variables
        state_new = state.clone()

        # Equivalent strain and its gradient, which directs the tangent term
        if self.eq_strain == "rankine":
            L, Q = torch.linalg.eigh(eps_new)
            # Find largest eigenvalue by magnitude
            idx = L.abs().argmax(dim=-1, keepdim=True)
            eps_eq = torch.take_along_dim(L, idx, dim=-1).squeeze(-1)
            n = torch.take_along_dim(Q, idx.unsqueeze(-2), dim=-1).squeeze(-1)
            deps_eq = torch.einsum("...i,...j->...ij", n, n)
        elif self.eq_strain == "mises" and self.dim == 1:
            # The lateral contraction of a bar cancels against the scaling below
            eps_eq = eps_new[..., 0, 0].abs()
            deps_eq = eps_new.sign()
        elif self.eq_strain == "mises":
            # Full strain tensor, whose out-of-plane part is zero in plane strain
            dim = self.dim
            eps_3d = torch.zeros(*eps_new.shape[:-2], 3, 3)
            eps_3d[..., :dim, :dim] = eps_new
            trace = eps_3d.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            dev = eps_3d - trace[..., None, None] / 3.0 * torch.eye(3)
            # Scaled so that the equivalent strain is the axial strain of a
            # uniaxial tension, which keeps eps_0 the uniaxial initiation strain
            lbd = self.C[..., 0, 0, 1, 1]
            G = self.C[..., 0, 1, 0, 1]
            nu = lbd / (2.0 * (lbd + G))
            scale = (1.0 + nu) / 1.5**0.5
            tiny = torch.finfo(eps_new.dtype).tiny
            mag = torch.linalg.matrix_norm(dev).clamp(min=tiny)
            eps_eq = mag / scale
            deps_eq = (dev / (mag * scale)[..., None, None])[..., :dim, :dim]
        else:
            raise NotImplementedError(
                f"Equivalent strain '{self.eq_strain}' is not implemented for "
                f"{type(self).__name__}."
            )

        # Update kappa and damage
        kappa_new = torch.maximum(kappa, eps_eq)
        D_new = self.d(kappa_new, cl)
        D_prime = self.d_prime(kappa_new, cl)

        # Update stress, recovering the undamaged stress the last step degraded.
        # A fully damaged point stores none, so the clamped division returns zero.
        intact = (1.0 - D)[..., None, None].clamp(min=torch.finfo(stress.dtype).tiny)
        sigma_trial = stress / intact + torch.einsum(
            "...ijkl,...kl->...ij", self.C, H_inc - de0
        )
        stress_new = (1 - D_new)[:, None, None] * sigma_trial

        # Update state variables
        state_new[..., 0] = kappa_new
        state_new[..., 1] = D_new

        # Update tangent stiffness
        ddsdde = (1.0 - D_new)[..., None, None, None, None] * self.C
        if iter > 0:
            active = D_new > D
            ddsdde[active] -= D_prime[active, None, None, None, None] * torch.einsum(
                "...ij,...kl->...ijkl", sigma_trial[active], deps_eq[active]
            )
        return stress_new, state_new, ddsdde


class IsotropicDamagePlaneStrain(IsotropicDamage3D, IsotropicElasticityPlaneStrain):
    """Isotropic damage material model for plane strain problems.

    Args:
        E (Tensor | float): Young's modulus.
            *Shape:* `()` for a scalar or `(N,)` for a batch of materials.
        nu (Tensor | float): Poisson's ratio.
            *Shape:* `()` for a scalar or `(N,)` for a batch of materials.
        d (Callable): Damage evolution function $D(\\kappa, l_c)$.
        d_prime (Callable): Derivative of the damage evolution
            $D'(\\kappa, l_c)$.
        eq_strain (Literal["rankine", "mises"]): Type of equivalent strain
            measure used for damage driving.
        rho (Tensor | float): Mass density. Default is `1.0`.

    Notes:
        - Small-strain assumption with plane strain condition.
        - Two internal state variables (``n_state = 2``):
          $\\kappa$ (damage driving variable) and $D$ (damage variable).
        - Supports batched/vectorized material parameters.

    Info: Plane strain damage
        The model of `IsotropicDamage3D` carries over unchanged: the vanishing
        out-of-plane strain is a third principal strain of zero, which never
        exceeds an in-plane one in magnitude and contributes no tangent term.
        For ``"mises"``, it still enters the deviator through the trace.
    """


class IsotropicDamagePlaneStress(IsotropicDamage3D, IsotropicElasticityPlaneStress):
    """Isotropic damage material model for plane stress problems.

    Args:
        E (Tensor | float): Young's modulus.
            *Shape:* `()` for a scalar or `(N,)` for a batch of materials.
        nu (Tensor | float): Poisson's ratio.
            *Shape:* `()` for a scalar or `(N,)` for a batch of materials.
        d (Callable): Damage evolution function $D(\\kappa, l_c)$.
        d_prime (Callable): Derivative of the damage evolution
            $D'(\\kappa, l_c)$.
        eq_strain (Literal["rankine", "mises"]): Type of equivalent strain
            measure used for damage driving.
        rho (Tensor | float): Mass density. Default is `1.0`.

    Notes:
        - Small-strain assumption with plane stress condition.
        - Two internal state variables (``n_state = 2``):
          $\\kappa$ (damage driving variable) and $D$ (damage variable).
        - Supports batched/vectorized material parameters.
        - The external strain `de0` is not condensed, so the equivalent strain
          follows the total in-plane strain, as it does in `IsotropicDamage3D`.

    Info: Plane stress damage
        A scalar damage leaves the plane stress condition untouched, since
        $\\sigma_{33} = (1 - D) (\\mathbb{C} : \\pmb{\\varepsilon})_{33} = 0$
        holds for $D < 1$ exactly when the undamaged condition does, so the
        out-of-plane strain is the elastic one,

        $$
            \\varepsilon_{33} = -\\frac{\\nu}{1 - \\nu}
                (\\varepsilon_{11} + \\varepsilon_{22}).
        $$

        It enters the equivalent strain, where it may exceed the in-plane
        principal strains in magnitude, and varies with the in-plane strain, so
        the gradient $\\pmb{g}$ of the equivalent strain in the full strain
        tensor, $n_k n_l$ for ``"rankine"``, reduces to

        $$
            \\frac{\\partial \\kappa}{\\partial \\varepsilon_{kl}}
                = g_{kl} - g_{33} \\frac{\\nu}{1 - \\nu} \\delta_{kl}.
        $$
    """

    def step(
        self,
        H_inc: Tensor,
        F: Tensor,
        stress: Tensor,
        state: Tensor,
        de0: Tensor,
        cl: Tensor,
        iter: int,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Performs a strain increment with the plane stress damage model.

        Args:
            H_inc (Tensor): Incremental displacement gradient.
                *Shape:* `(..., 2, 2)`, where `...` represents batch dimensions.
            F (Tensor): Current deformation gradient.
                *Shape:* `(..., 2, 2)`, same as `H_inc`.
            stress (Tensor): Current Cauchy stress tensor.
                *Shape:* `(..., 2, 2)`.
            state (Tensor): Internal state variables, here $\\kappa$ and $D$.
                *Shape:* `(..., 2)`.
            de0 (Tensor): External small strain increment (e.g., thermal).
                *Shape:* `(..., 2, 2)`.
            cl (Tensor): Characteristic lengths.
                *Shape:* `(...)`.
            iter (int): Newton iteration.

        Returns:
            stress_new (Tensor): Updated Cauchy stress tensor.
                *Shape:* `(..., 2, 2)`.
            state_new (Tensor): Updated internal state.
                *Shape:* same as `state`.
            ddsdde (Tensor): Algorithmic tangent stiffness tensor.
                *Shape:* `(..., 2, 2, 2, 2)`.
        """
        # Compute total in-plane strain
        H_new = (F - torch.eye(2)) + H_inc
        eps = 0.5 * (H_new.transpose(-1, -2) + H_new)

        # Extract state variables
        kappa = state[..., 0]
        D = state[..., 1]
        state_new = state.clone()

        # Out-of-plane strain from the plane stress condition
        nu = self.C[..., 0, 0, 1, 1] / self.C[..., 0, 0, 0, 0]
        ratio = nu / (1.0 - nu)
        eps_33 = -ratio * (eps[..., 0, 0] + eps[..., 1, 1])

        # Equivalent strain from the full strain tensor, and its gradient in it
        eps_3d = torch.zeros(*eps.shape[:-2], 3, 3)
        eps_3d[..., :2, :2] = eps
        eps_3d[..., 2, 2] = eps_33
        if self.eq_strain == "rankine":
            L, Q = torch.linalg.eigh(eps_3d)
            idx = L.abs().argmax(dim=-1, keepdim=True)
            eps_eq = torch.take_along_dim(L, idx, dim=-1).squeeze(-1)
            n = torch.take_along_dim(Q, idx.unsqueeze(-2), dim=-1).squeeze(-1)
            g = torch.einsum("...i,...j->...ij", n, n)
        elif self.eq_strain == "mises":
            trace = eps_3d.diagonal(dim1=-2, dim2=-1).sum(dim=-1)
            dev = eps_3d - trace[..., None, None] / 3.0 * torch.eye(3)
            scale = (1.0 + nu) / 1.5**0.5
            tiny = torch.finfo(eps.dtype).tiny
            mag = torch.linalg.matrix_norm(dev).clamp(min=tiny)
            eps_eq = mag / scale
            g = dev / (mag * scale)[..., None, None]
        else:
            raise NotImplementedError(
                f"Equivalent strain '{self.eq_strain}' is not implemented for "
                f"{type(self).__name__}."
            )

        # Update kappa and damage
        kappa_new = torch.maximum(kappa, eps_eq)
        D_new = self.d(kappa_new, cl)
        D_prime = self.d_prime(kappa_new, cl)

        # Update stress, recovering the undamaged stress the last step degraded.
        # A fully damaged point stores none, so the clamped division returns zero.
        intact = (1.0 - D)[..., None, None].clamp(min=torch.finfo(stress.dtype).tiny)
        sigma_trial = stress / intact + torch.einsum(
            "...ijkl,...kl->...ij", self.C, H_inc - de0
        )
        stress_new = (1 - D_new)[..., None, None] * sigma_trial

        # Update state variables
        state_new[..., 0] = kappa_new
        state_new[..., 1] = D_new

        # Update tangent stiffness, where the out-of-plane strain adds a term
        ddsdde = (1.0 - D_new)[..., None, None, None, None] * self.C
        if iter > 0:
            active = D_new > D
            oop = (g[..., 2, 2] * ratio)[..., None, None]
            dkappa = g[..., :2, :2] - oop * torch.eye(2)
            ddsdde[active] -= D_prime[active, None, None, None, None] * torch.einsum(
                "...ij,...kl->...ijkl", sigma_trial[active], dkappa[active]
            )
        return stress_new, state_new, ddsdde


class IsotropicDamage1D(IsotropicDamage3D, IsotropicElasticity1D):
    """Isotropic damage material model in 1D.

    Args:
        E (Tensor | float): Young's modulus.
            *Shape:* `()` for a scalar or `(N,)` for a batch of materials.
        d (Callable): Damage evolution function $D(\\kappa, l_c)$.
        d_prime (Callable): Derivative of the damage evolution
            $D'(\\kappa, l_c)$.
        eq_strain (Literal["rankine", "mises"]): Type of equivalent strain
            measure used for damage driving.
        rho (Tensor | float): Mass density. Default is `1.0`.

    Notes:
        - Small-strain assumption.
        - Two internal state variables (``n_state = 2``):
          $\\kappa$ (damage driving variable) and $D$ (damage variable).
        - Supports batched/vectorized material parameters.
        - $\\kappa$ never decreases, so ``"rankine"`` damages a bar in tension
          alone, while ``"mises"`` also damages it in compression.

    Info: Uniaxial damage
        The single strain is the only principal strain, so the model of
        `IsotropicDamage3D` reduces to $\\sigma = (1 - D) E \\varepsilon$ with
        $\\kappa = \\max(\\kappa_n, \\varepsilon)$ and the tangent
        $(1 - D) E - D' \\sigma^{\\text{trial}}$. For ``"mises"``, the equivalent
        strain is $|\\varepsilon|$.
    """

    dim = 1

    def __init__(
        self,
        E: float | Tensor,
        d: Callable,
        d_prime: Callable,
        eq_strain: Literal["rankine", "mises"],
        rho: float | Tensor = 1.0,
    ):
        IsotropicElasticity1D.__init__(self, E, rho)
        self.d = d
        self.d_prime = d_prime
        self.eq_strain: Literal["rankine", "mises"] = eq_strain
