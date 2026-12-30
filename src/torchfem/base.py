import math
from abc import ABC, abstractmethod
from collections.abc import Iterable
from functools import cached_property, partial
from itertools import pairwise
from typing import Literal

import torch
from torch import Tensor

from .elements import Element
from .materials import HeatMaterial, Material, MechanicsMaterial
from .report import solve_report
from .sparse import (
    ConvergenceError,
    Solve,
    border,
    check_declared,
    differentiable_modal_eigsolve,
    differentiable_sparse_solve,
    newton_solve,
    resolve_method,
    sparse_solve,
)


def skew(r: Tensor, dim: int) -> Tensor:
    """Columns of the `theta x r` operator: the basis vector `e_b` crossed into r.

    Padded to three components, so 2D rotates about z alone.
    """
    r = torch.cat([r, torch.zeros(len(r), 3 - dim)], dim=1)
    eye = torch.eye(3).expand(len(r), 3, 3)
    cross = torch.linalg.cross(eye, r[:, None, :].expand(-1, 3, -1), dim=-1)
    return cross.transpose(1, 2)


def near_null_space(nodes: Tensor, n_dof_per_node: int) -> Tensor:
    """The near-null space an algebraic multigrid setup needs for a mesh.

    Rigid body motions where the nodes carry them, and a constant field otherwise,
    as a heat model has. Rotational degrees of freedom enter the rotation modes, so
    a shell gets the same six modes as a solid.
    """
    dim = nodes.shape[1]
    if n_dof_per_node < dim:
        return torch.ones(n_dof_per_node * len(nodes), 1)
    axes = (0, 1, 2) if dim == 3 else (2,)
    modes = torch.zeros(n_dof_per_node * len(nodes), dim + len(axes))
    base = torch.arange(len(nodes)) * n_dof_per_node
    r = skew(nodes, dim)
    for a in range(dim):
        modes[base + a, a] = 1.0
        for b, axis in enumerate(axes):
            modes[base + a, dim + b] = r[:, a, axis]
    if n_dof_per_node > dim:
        for b in range(len(axes)):
            modes[base + dim + b, dim + b] = 1.0
    return modes


class FEM(ABC):
    """Abstract base class for all finite-element models.

    A model is defined by nodal coordinates, an element connectivity, and a
    material. Loads and boundary conditions are set through attributes of the
    concrete model classes, and the quasi-static solution is computed with
    `solve()`.

    Attributes:
        nodes: Nodal coordinates with shape [n_nod, n_dim].
        elements: Element connectivity with shape [n_elem, nodes_per_element].
        material: Vectorized material model (or None for laminate shells).
        constraints: Boolean mask of constrained degrees of freedom with shape
            [n_nod, n_dof_per_node].
        n_nod: Number of nodes.
        n_elem: Number of elements.
        n_dofs: Total number of degrees of freedom.
    """

    supports_finite_strain = True
    element_types: tuple[type[Element], ...]

    def __init__(self, nodes: Tensor, elements: Tensor, material: Material | None):
        """Initialize a finite-element model.

        Args:
            nodes: Nodal coordinates with shape [n_nod, n_dim].
            elements: Connectivity with shape [n_elem, n_nodes_per_element].
            material: Material model. If not vectorized, it is vectorized over
                elements during initialization. May be ``None`` for shells that
                use a laminate section instead.
        """

        # Store nodes and elements
        self.nodes = nodes
        self.elements = elements.long()  # packed with `<< 32` into int64 below

        # Compute problem size
        self.n_dofs = self.n_dof_per_node * nodes.shape[0]
        self.n_nod = nodes.shape[0]
        self.n_dim = nodes.shape[1]
        self.n_elem = len(self.elements)
        self.n_int = len(self.etype.iweights)

        # Initialize boundary conditions
        self._neumann = torch.zeros(self.n_nod, self.n_dof_per_node)
        self._dirichlet = torch.zeros(self.n_nod, self.n_dof_per_node)
        self._constraints = torch.zeros(
            self.n_nod, self.n_dof_per_node, dtype=torch.bool
        )
        self._external_gradient = torch.zeros(self.n_elem, *self.n_flux)

        # Global tangent, empty until assembled and reused where it is constant
        self.K = torch.empty(0)

        # Robin conditions as the element of each facet, its matrix ∫ Nᵀ C N dA and
        # its vector ∫ Nᵀ C u_inf dA in the degrees of freedom of that element, and
        # the nodes of all facets
        n = self.n_dof_per_node * self.etype.nodes
        device = nodes.device
        self._robin = (
            torch.zeros(0, dtype=torch.long, device=device),
            torch.zeros(0, n, n, device=device),
            torch.zeros(0, n, device=device),
            torch.zeros(0, dtype=torch.long, device=device),
        )

        # Compute mapping from local to global indices
        idx = (self.n_dof_per_node * self.elements).unsqueeze(-1) + torch.arange(
            self.n_dof_per_node
        )
        self.idx = idx.reshape(self.n_elem, -1).to(torch.int32)

        # Sparse assembly maps, built from the node adjacency and expanded by
        # degree of freedom, which leaves n_dof_per_node**2 fewer keys to sort.
        ndof = self.n_dof_per_node
        dof = torch.arange(ndof, dtype=torch.int32)
        nod = torch.arange(self.n_nod)
        el = self.elements.contiguous()
        pair = (el.unsqueeze(-1) << 32) | el.unsqueeze(1)
        loop = (nod << 32) | nod  # a node with itself, so no row lacks a diagonal
        packed = torch.unique(torch.cat([pair.ravel(), loop]))
        deg = torch.bincount(packed >> 32, minlength=self.n_nod)
        node_crow = torch.cat([deg.new_zeros(1), deg.cumsum(0)]).to(torch.int32)
        entry = torch.searchsorted(packed, pair, out_int32=True)
        block = ndof * (entry - node_crow[el][..., None])
        diag = torch.searchsorted(packed, loop, out_int32=True) - node_crow[:-1]
        node_col = ((ndof * (packed % 2**32)).to(torch.int32)[..., None] + dof).ravel()
        del pair, loop, packed, entry

        # Each node row becomes ndof rows repeating that node's columns
        length = (ndof * deg).repeat_interleave(ndof)
        crow = torch.cat([length.new_zeros(1), length.cumsum(0)]).to(torch.int32)
        shift = (ndof * node_crow[:-1]).repeat_interleave(ndof) - crow[:-1]
        pos = shift.repeat_interleave(length)
        pos += torch.arange(len(pos), dtype=torch.int32)
        self.col = node_col[pos]
        del node_col, shift, pos

        # Entry (p, i, q, j) of an element goes to the row of node p and dof i,
        # into the column block of node q, at dof j
        row = crow[(ndof * el)[..., None] + dof]
        self.k_map = (row[..., None, None] + block[:, :, None, :, None] + dof).ravel()
        self.diag_map = (crow[:-1].view(-1, ndof) + ndof * diag[:, None] + dof).ravel()
        self.crow = crow
        if self.nodes.is_cuda:
            torch.cuda.empty_cache()

        # A model takes only a material of its own physics and dimension.
        self.material: Material | None
        base = HeatMaterial if isinstance(self, Heat) else MechanicsMaterial
        dim = self.n_flux[-1]
        if material is not None and (
            not isinstance(material, base) or material.dim != dim
        ):
            raise ValueError(
                f"{type(self).__name__} needs a {dim}D {base.__name__}, not a "
                f"{material.dim}D {type(material).__name__}."
            )

        # Only a model formulated for it can integrate a finite strain stress.
        if (
            material is not None
            and material.finite_strain
            and not self.supports_finite_strain
        ):
            raise NotImplementedError(
                f"Geometric nonlinearity is not implemented for {type(self).__name__}."
            )

        # Vectorize material
        if material is None or material.is_vectorized:
            self.material = material
        else:
            self.material = material.vectorize(self.n_elem)

    @property
    def n_state(self) -> int:
        """Number of internal state variables per integration point."""
        assert self.material is not None
        return self.material.n_state

    @property
    def volume_scale(self) -> Tensor:
        """Volume per unit element measure, i.e. thickness or cross section area."""
        return torch.ones(self.n_elem, device=self.nodes.device)

    @property
    @abstractmethod
    def n_flux(self) -> list[int]:
        """Shape of the flux tensor."""
        raise NotImplementedError

    @property
    @abstractmethod
    def n_dof_per_node(self) -> int:
        """Number of degrees of freedom per node."""
        raise NotImplementedError

    def __repr__(self) -> str:
        name, etype = type(self).__name__, self.etype.__name__
        return (
            f"<torch-fem {name} ({self.n_nod} nodes, {self.n_elem} {etype} elements)>"
        )

    @property
    def etype(self) -> type[Element]:
        """The one of `element_types` with the nodes per element of the mesh."""
        for element in self.element_types:
            if element.nodes == self.elements.shape[1]:
                return element
        raise ValueError("Element type not supported.")

    @cached_property
    def char_lengths(self) -> Tensor:
        """Characteristic element lengths, the element measure to the power 1/dim."""
        return self.integrate_field() ** (1 / self.etype.iso_dim)

    @property
    @abstractmethod
    def initial_grad(self) -> Tensor:
        """Initial gradient field value at integration points."""
        raise NotImplementedError

    def compute_k(self, detJ: Tensor, BCB: Tensor) -> Tensor:
        """Element stiffness contribution, scaled by `volume_scale`.

        Args:
            detJ: Jacobian determinant at the current integration point.
            BCB: Material tangent transformed by gradient operators.

        Returns:
            Element stiffness contribution tensor.
        """
        return BCB.mul_((self.volume_scale * detJ)[:, None, None])

    def compute_f(self, detJ: Tensor, B: Tensor, S: Tensor) -> Tensor:
        """Element internal force contribution, scaled by `volume_scale`.

        Args:
            detJ: Jacobian determinant at the current integration point.
            B: Gradient operator at the current integration point.
            S: Stress or flux-like constitutive quantity.

        Returns:
            Element internal nodal force contribution.
        """
        return torch.einsum("...,...,...iI,...Ai->...IA", self.volume_scale, detJ, B, S)

    @abstractmethod
    def plot(self, u: float | Tensor = 0.0, **kwargs):
        """Visualize the model and optionally a solution field.

        Args:
            u: Optional nodal field or scale factor, depending on subclass.
            **kwargs: Backend-specific plotting keyword arguments.
        """
        raise NotImplementedError

    def compute_m(self, detJ: Tensor, rho: Tensor) -> Tensor:
        """Mass per unit reference measure of each element at an integration point.

        Args:
            detJ: Jacobian determinant at the current integration point.
            rho: Material density at the current integration point.

        Returns:
            Mass weights with shape [n_elem], scaled by `volume_scale`.
        """
        return rho * self.volume_scale * detJ

    def k0(self) -> Tensor:
        """Compute the element matrix of the reference state.

        Returns:
            Element stiffness for a mechanics model and element conductivity for
            a thermal one, with shape [n_elem, n_dof_elem, n_dof_elem].
        """
        u = torch.zeros(self.n_nod, self.n_dof_per_node)
        grad = torch.zeros(self.n_int, self.n_elem, *self.n_flux)
        grad[:] = self.initial_grad
        flux = torch.zeros(self.n_int, self.n_elem, *self.n_flux)
        state = torch.zeros(self.n_int, self.n_elem, self.n_state)
        du = torch.zeros(self.n_nod, self.n_dof_per_node)
        de0 = torch.zeros(self.n_elem, *self.n_flux)
        self.K = torch.empty(0)
        k, _, _, _, _ = self.integrate_material(u, grad, flux, state, du, de0, 0)
        assert k is not None
        return k

    @abstractmethod
    def integrate_material(
        self,
        u_prev: Tensor,
        grad_prev: Tensor,
        flux_prev: Tensor,
        state_prev: Tensor,
        du: Tensor,
        de0: Tensor,
        iter: int,
        compute_stiffness: bool = True,
    ) -> tuple[Tensor | None, Tensor, Tensor, Tensor, Tensor]:
        """Integrate constitutive response over all integration points.

        Args:
            u_prev: Nodal field at previous converged step.
            grad_prev: Previous gradient field at integration points.
            flux_prev: Previous flux or stress at integration points.
            state_prev: Previous material internal variables.
            du: Incremental nodal unknown for the current Newton evaluation.
            de0: Incremental external gradient-like loading term.
            iter: Newton iteration index.
            compute_stiffness: If True, compute and return stiffness.

        Returns:
            Tuple of element stiffness (or None when skipped), element
            internal forces, updated gradients, updated fluxes, and updated
            material state.
        """
        raise NotImplementedError

    @property
    def constraints(self) -> Tensor:
        """Boolean mask of constrained DOFs with shape [n_nod, n_dof_per_node]."""
        return self._constraints

    @constraints.setter
    def constraints(self, value: Tensor):
        if not value.shape == (self.n_nod, self.n_dof_per_node):
            raise ValueError("Constraints must have shape [n_nod, n_dof_per_node].")
        if value.dtype != torch.bool:
            raise TypeError("Constraints must be a boolean tensor.")
        self._constraints = value.to(self.nodes.device)

    def eval_shape_functions(self, xi: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Evaluate shape functions and gradients at local coordinates.

        Args:
            xi: Local element coordinates where quantities are evaluated.

        Returns:
            Tuple of shape functions N, gradient operators B, and Jacobian
            determinants detJ.

        Raises:
            ValueError: If any element has non-positive Jacobian determinant.
        """
        nodes = self.nodes[self.elements, :]
        xi = xi.to(nodes.device)
        b = self.etype.B(xi)
        J = torch.einsum("...iN, ANj -> ...Aij", b, nodes)
        # Closed form inverse
        if J.shape[-1] == 2:
            J11, J12, J21, J22 = J.flatten(-2).unbind(-1)
            detJ = J11 * J22 - J12 * J21
            adjJ = torch.stack([J22, -J12, -J21, J11], -1).unflatten(-1, (2, 2))
        else:
            r1, r2, r3 = J.unbind(-2)
            cross = torch.linalg.cross
            c1, c2, c3 = cross(r2, r3), cross(r3, r1), cross(r1, r2)
            detJ = torch.linalg.vecdot(r1, c1)
            adjJ = torch.stack([c1, c2, c3], -1)
        if torch.any(detJ <= 0.0):
            raise ValueError("Negative Jacobian. Check element numbering.")
        adjJ /= detJ[..., None, None]
        d = J.shape[-1]
        eye = torch.eye(d, dtype=b.dtype, device=b.device)
        C = torch.einsum("...jN,ik->...ijNk", b, eye).flatten(-2).flatten(-3, -2)
        B = (adjJ.flatten(-2) @ C).unflatten(-1, (-1, d)).mT
        return self.etype.N(xi), B, detJ

    def near_null_space(self) -> Tensor:
        """The near-null space an algebraic multigrid setup needs for this model."""
        return near_null_space(self.nodes, self.n_dof_per_node)

    @property
    def symmetric_tangent(self) -> bool:
        """Whether the material tangent has major symmetry."""
        return self.material is None or self.material.symmetric_tangent

    @property
    def finite_strain(self) -> bool:
        """Whether the material is formulated for finite strain."""
        return self.material is not None and self.material.finite_strain

    def integrate_shape_functions(self) -> Tensor:
        """Integrate each shape function over its element.

        Returns:
            Integrals of the nodal shape functions with shape
            [n_elem, nodes_per_element]. They sum to the element volume or area.
        """
        N, _, detJ = self.eval_shape_functions(self.etype.ipoints)
        return torch.einsum("i,in,ie->en", self.etype.iweights.to(detJ), N, detJ)

    def integrate_field(self, field: Tensor | None = None) -> Tensor:
        """Integrate a nodal scalar field over each element.

        The measure is that of the mesh and excludes `volume_scale`, so a planar
        model integrates over areas and a truss over lengths. Scaling to a volume
        is left to the caller, which keeps this constant where a thickness or a
        cross section is a design variable.

        Args:
            field: Nodal scalar values with shape [n_nod]. If None, integrates
                a unit field and therefore returns the measure of each element.

        Returns:
            Per-element integral values with shape [n_elem].
        """
        w = self.integrate_shape_functions()
        if field is None:
            return w.sum(dim=1)
        return (w * field[self.elements]).sum(dim=1)

    def integrate_mass(self) -> Tensor:
        """Integrate the consistent element mass matrix ∫ ρ Nᵀ N dV.

        The volume includes `volume_scale`.

        Returns:
            Element mass matrix tensor with shape [n_elem, n_dof_elem, n_dof_elem].
        """
        assert self.material is not None
        N, _, detJ = self.eval_shape_functions(self.etype.mass_ipoints)
        w = self.etype.mass_iweights.to(detJ)
        dm = self.compute_m(detJ, self.material.rho)
        m = torch.einsum("i,in,im,ie->enm", w, N, N, dm)
        return torch.kron(m, torch.eye(self.n_dof_per_node).to(m)[None])

    def integrate_hessian(self, modulus: Tensor | float) -> Tensor:
        """Integrate the element matrix of the regularization energy ½ k ∇∇u ⋮ ∇∇u.

        Args:
            modulus: Modulus k, a float or with shape [n_elem].

        Returns:
            Element matrix tensor with shape [n_elem, n_dof_elem, n_dof_elem].

        Raises:
            NotImplementedError: If the field gradient is not the plain gradient.
        """
        # The pull-back needs the plain gradient of elements spanning their space
        if self.n_flux != [self.etype.iso_dim, self.nodes.shape[1]]:
            raise NotImplementedError(f"{type(self).__name__} is not supported.")

        # G pulls the reference Hessian, less the curvature of the isoparametric map,
        # back with ∂ξ/∂X = B · iso_coords, as the shape functions reproduce ξ.
        _, B, detJ = self.eval_shape_functions(self.etype.ipoints)
        X = self.nodes[self.elements]
        H = self.etype.H(self.etype.ipoints.to(B))
        H = H[:, None] - torch.einsum("pijM,EMk,pEkN->pEijN", H, X, B)
        dxi = B @ self.etype.iso_coords.to(B)
        G = torch.einsum("pEai,pEbj,pEijN->pEabN", dxi, dxi, H)
        dV = self.etype.iweights.to(B)[:, None] * self.volume_scale * detJ
        S = torch.einsum("pE,pEabN,pEabM->ENM", dV * modulus, G, G)
        return torch.kron(S, torch.eye(self.n_dof_per_node).to(S)[None])

    def assemble_matrix(self, k: Tensor, con: Tensor) -> Tensor:
        """Assemble a global sparse matrix from element contributions.

        Args:
            k: Element matrix contributions.
            con: Flattened indices of constrained global degrees of freedom.

        Returns:
            Global CSR matrix with Dirichlet constraints enforced.
        """

        # Fill in stiffness matrix values at appropriate indices
        val = torch.zeros(self.col.numel())
        val.index_add_(0, self.k_map, k.ravel())

        # Apply Dirichlet boundary conditions. CSR stores no row per entry.
        constrained = torch.zeros(self.n_dofs, dtype=torch.bool)
        constrained[con] = True
        row = torch.repeat_interleave(constrained, self.crow.diff())
        val[row | constrained[self.col]] = 0.0
        val[self.diag_map[con]] = 1.0

        # Create sparse global stiffness matrix
        with torch.sparse.check_sparse_tensor_invariants(False):
            return torch.sparse_csr_tensor(
                self.crow, self.col, val, size=(self.n_dofs, self.n_dofs)
            )

    def assemble_rhs(self, f: Tensor) -> Tensor:
        """Assemble a global right-hand-side vector from element values.

        Args:
            f: Element nodal vector contributions.

        Returns:
            Global vector with shape [n_dofs].
        """

        # Initialize global right hand side vector
        F = torch.zeros((self.n_dofs), device=f.device)

        # Ravel indices and values
        indices = self.idx.ravel()
        values = f.ravel()

        return F.index_add_(0, indices, values)

    def _scatter(self, conn: Tensor, contrib: Tensor) -> Tensor:
        """Scatter per-node load contributions of elements or facets to the nodes."""
        f = torch.zeros(self.n_nod, contrib.shape[-1], device=self.nodes.device)
        return f.index_add_(0, conn.ravel(), contrib.flatten(0, 1))

    def _boundary_facets(self, mask: Tensor) -> tuple[Tensor, Tensor]:
        """Select boundary facets whose nodes all lie in a nodal mask.

        A facet is on the boundary if it belongs to exactly one element, so facets
        inside the selection are dropped rather than loaded twice. Returns their
        connectivity and their rows in the facet table, where facet `i` of element
        `e` is row `e * n_facets + i`.
        """
        device = self.elements.device
        table = self.etype.facets.to(device)
        facets = self.elements[:, table].reshape(-1, table.shape[1])
        rows = torch.nonzero(mask[facets].all(dim=1)).ravel()
        facets = facets[rows]
        _, inv, count = torch.unique(
            facets.sort(dim=1).values, dim=0, return_inverse=True, return_counts=True
        )
        # Keep the first occurrence of each facet, so its node winding is preserved
        first = torch.full((len(count),), len(inv), device=device)
        first.scatter_reduce_(
            0, inv, torch.arange(len(inv), device=device), reduce="amin"
        )
        kept = first[count == 1]
        return facets[kept], rows[kept]

    def facet_measure(self, conn: Tensor, N: Tensor, detJ: Tensor) -> Tensor:
        """Measure of the facets per unit reference measure at the quadrature points."""
        return detJ

    def _facet_jacobian(
        self, conn: Tensor, ftype: type[Element]
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Shape functions, Jacobian and measure of facets at the quadrature points."""
        xi = ftype.ipoints.to(self.nodes)
        N = ftype.N(xi)
        # The facet Jacobian is not square, so the measure is sqrt(det(J J^T))
        J = torch.einsum("iaN,eNj->ieaj", ftype.B(xi), self.nodes[conn])
        detJ = torch.sqrt(torch.linalg.det(J @ J.transpose(-1, -2)))
        return N, J, self.facet_measure(conn, N, detJ)

    def _integrate_facet_load(
        self, conn: Tensor, ftype: type[Element], load: Tensor
    ) -> Tensor:
        """Consistent nodal loads from a distributed load on the given facets."""
        N, J, detJ = self._facet_jacobian(conn, ftype)
        load = load.to(detJ)
        if load.dim() == 0 and self.n_dof_per_node > 1:
            # A scalar is a pressure acting along the outward normal
            if J.shape[-2] == 2:  # face of a volume element or a shell element
                n = torch.linalg.cross(J[..., 0, :], J[..., 1, :], dim=-1)
            else:  # edge of a planar element
                n = torch.stack([J[..., 0, 1], -J[..., 0, 0]], dim=-1)
            val = load * torch.nn.functional.normalize(n, dim=-1)
        else:
            # A uniform load is broadcast to one value per facet
            per_facet = load if load.dim() == 2 else load.reshape(1, -1)
            val = per_facet.expand(len(conn), -1).expand(len(N), -1, -1)
        weights = ftype.iweights.to(detJ)
        contrib = torch.einsum("i,in,ie,iek->enk", weights, N, detJ, val)
        return self._scatter(conn, contrib)

    def _facet_terms(
        self, mask: Tensor, coefficient: Tensor, ambient: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Facet matrices ∫ Nᵀ C N dA and vectors ∫ Nᵀ C u_inf dA on a boundary.

        `coefficient` is `C` with shape [n_facet, d, d] and `ambient` is `u_inf` with
        shape [n_facet, d] for `d` degrees of freedom per node, or broadcast to them.
        Returns the facets, their rows in the facet table, and the terms in the
        degrees of freedom of the facet nodes.
        """
        if self.etype.iso_dim == 1:
            raise NotImplementedError(f"{type(self).__name__} has no surfaces.")
        ftype = self.etype.facet_type
        facets, rows = self._boundary_facets(mask)
        N, _, detJ = self._facet_jacobian(facets, ftype)
        elems = rows // len(self.etype.facets)
        w = ftype.iweights.to(detJ)[:, None] * detJ * self.volume_scale[elems]
        d = self.n_dof_per_node
        C = coefficient.to(detJ).expand(len(elems), d, d)
        u_inf = ambient.to(detJ).expand(len(elems), d)
        k = torch.einsum("ie,eab,in,im->enamb", w, C, N, N).flatten(3, 4).flatten(1, 2)
        f = torch.einsum("ie,eab,eb,in->ena", w, C, u_inf, N).flatten(1)
        return facets, rows, k, f

    def _add_robin(self, mask: Tensor, coefficient: Tensor, ambient: Tensor):
        """Add a Robin condition `flux = C (u - u_inf)` on boundary facets in a mask."""
        facets, rows, k_facet, f_facet = self._facet_terms(mask, coefficient, ambient)
        # Facet terms in the local degrees of freedom of the parent element
        device = self.nodes.device
        d, table = self.n_dof_per_node, self.etype.facets.to(device)
        elems, slots = rows // len(table), table[rows % len(table)]
        dofs = (d * slots[:, :, None] + torch.arange(d, device=device)).flatten(1)
        at = torch.arange(len(elems), device=device)[:, None]
        n = d * self.etype.nodes
        k = torch.zeros(len(elems), n, n, device=device)
        f = torch.zeros(len(elems), n, device=device)
        k[at[:, :, None], dofs[:, :, None], dofs[:, None, :]] = k_facet
        f[at, dofs] = f_facet
        new = (elems, k, f, facets.ravel())
        self._robin = tuple(torch.cat(x) for x in zip(self._robin, new))

    def integrate_body_load(self, load: float | Tensor) -> Tensor:
        """Consistent nodal loads from a load per unit volume, e.g. gravity.

        Args:
            load: Load per unit volume as a float, with shape [k] if uniform, or with
                shape [n_elem, k] to vary it per element. `k` is the number of loaded
                degrees of freedom per node, i.e. `n_dim` for a force and 1 for a heat
                source.

        Returns:
            Nodal loads with shape [n_nod, k], to be added to `forces` or `heat_flux`.
        """
        load = torch.as_tensor(load, dtype=self.nodes.dtype, device=self.nodes.device)
        # A uniform load is broadcast to one value per element
        per_elem = load if load.dim() == 2 else load.reshape(1, -1)
        w = self.integrate_shape_functions() * self.volume_scale[:, None]
        contrib = torch.einsum("en,ek->enk", w, per_elem.expand(self.n_elem, -1))
        return self._scatter(self.elements, contrib)

    def integrate_surface_load(self, mask: Tensor, load: float | Tensor) -> Tensor:
        """Consistent nodal loads from a load per unit area on a surface.

        The surface is made up of the element faces whose nodes all lie in `mask`
        and that are on the boundary of the mesh.

        Args:
            mask: Boolean nodal mask with shape [n_nod] selecting the surface.
            load: Load per unit area. A float is a pressure acting along the outward
                normal, while shape [k] or [n_face, k] is a traction in global
                coordinates.

        Returns:
            Nodal loads with shape [n_nod, k], to be added to `forces` or `heat_flux`.
        """
        if self.etype.iso_dim != 3:
            raise NotImplementedError(
                f"{type(self).__name__} has no surfaces to load. Use "
                "integrate_line_load(...) or integrate_body_load(...) instead."
            )
        return self._integrate_facet_load(
            self._boundary_facets(mask)[0],
            self.etype.facet_type,
            torch.as_tensor(load, dtype=self.nodes.dtype),
        )

    def integrate_line_load(self, mask: Tensor, load: float | Tensor) -> Tensor:
        """Consistent nodal loads from a load per unit length on a line.

        The line is made up of the element edges whose nodes all lie in `mask` and
        that are on the boundary of the mesh.

        Args:
            mask: Boolean nodal mask with shape [n_nod] selecting the line.
            load: Load per unit length with shape [k] or [n_edge, k]. For a planar
                model a float is a pressure acting along the outward normal.

        Returns:
            Nodal loads with shape [n_nod, k], to be added to `forces` or `heat_flux`.
        """
        if self.etype.iso_dim != 2:
            raise NotImplementedError(
                f"{type(self).__name__} has no edges to load. Use "
                "integrate_surface_load(...) or integrate_body_load(...) instead."
            )
        load = torch.as_tensor(load, dtype=self.nodes.dtype)
        if load.dim() == 0 and self.n_dim == 3 and self.n_dof_per_node > 1:
            raise ValueError(
                "A line in 3D has no unique normal, so a scalar load is ambiguous. "
                "Pass a load vector instead."
            )
        return self._integrate_facet_load(
            self._boundary_facets(mask)[0], self.etype.facet_type, load
        )

    def _residual(
        self,
        F_ext: Tensor,
        DU: Tensor,
        de0: Tensor,
        k_visc: Tensor | None,
        k_hess: Tensor | None,
        con: Tensor,
        du: Tensor,
        i: int,
        prev: tuple[Tensor, Tensor, Tensor, Tensor],
        tangent: bool = True,
    ) -> tuple[Tensor, Tensor]:
        """Residual and tangent of one Newton iteration of a quasi-static solve.

        The leading arguments describe the substep and are bound to it with
        `partial(...)`, so the adjoint backward replays the substep they belong
        to rather than the last one a closure would have seen. `du`, `i` and
        `prev`, the state of the last converged substep, are what
        `newton_solve(...)` supplies per iteration. The adjoint backward passes
        `tangent=False` and gets the cached `K` back.
        """
        # Enforce Dirichlet BCs on increment
        du = du.clone()
        du[con] = DU[con]

        k, f_i, _, _, _ = self.integrate_material(*prev, du, de0, i, tangent)

        # Viscous stabilization (k is None when self.K is reused as-is)
        if k_visc is not None:
            du_e = du.view(-1, self.n_dof_per_node)[self.elements].flatten(1)
            f_i = f_i + torch.einsum("...ij,...j->...i", k_visc, du_e)
            if k is not None:
                k = k + k_visc

        # Second gradient regularization of the total field
        if k_hess is not None:
            u_e = (prev[0].ravel() + du).view(-1, self.n_dof_per_node)[self.elements]
            f_i = f_i + torch.einsum("...ij,...j->...i", k_hess, u_e.flatten(1))
            if k is not None:
                k = k + k_hess

        if k is not None:
            self.K = self.assemble_matrix(k, con)

        res = self.assemble_rhs(f_i) - F_ext
        res[con] = 0.0
        return res, self.K

    def solve(
        self,
        increments: Tensor | None = None,
        max_iter: int = 10,
        rtol: float = 1e-8,
        atol: float = 1e-6,
        stol: float = 1e-10,
        cutback_factor: float = 0.5,
        growth_factor: float = 1.1,
        max_cutbacks: int = 10,
        verbose: bool = False,
        method: Literal["direct", "cg", "bicgstab"] | None = None,
        preconditioner: Literal["amg", "jacobi", "none"] | None = None,
        device: str | None = None,
        return_intermediate: bool = False,
        aggregate_integration_points: bool = True,
        alpha: float = 0.0,
        hessian_modulus: Tensor | float | None = None,
        differentiable_parameters: Tensor | Iterable[Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Solve the quasi-static finite-element problem by load increments.

        Args:
            increments: Load scale factors starting at 0, typically [0, 1]. They
                may rise and fall, so a load cycle is expressed as a sequence like
                [0, 1, 0]. Results are always returned at exactly these values.
                If a Newton solve does not converge, the increment is subdivided
                internally and retried, and the substep is grown again after
                each success.
            max_iter: Maximum Newton iterations before an increment is cut back.
            rtol: Relative residual tolerance for Newton convergence.
            atol: Absolute residual tolerance for Newton convergence.
            stol: Tolerance used by iterative linear solvers.
            cutback_factor: Factor applied to the substep size after a Newton
                solve failed to converge.
            growth_factor: Factor applied to the substep size after a Newton
                solve converged, capped at the requested increment.
            max_cutbacks: Number of successive cutbacks accepted within an
                increment before the solve is given up.
            verbose: If True, reports the solver configuration and a table of
                per-increment progress.
            method: Linear solver method, chosen by size and tangent symmetry
                when omitted.
            preconditioner: Preconditioner for an iterative method, chosen by
                device and available backends when omitted.
            device: Optional device hint for the linear solver backend.
            return_intermediate: If True, returns values for all increments.
            aggregate_integration_points: If True, averages flux, gradient, and
                state over integration points.
            alpha: Damping factor for viscous stabilization. Dissipated
                energy is accumulated in `self.stabilization_energy`.
            hessian_modulus: Modulus k of the regularization energy ½ k ∇∇u ⋮ ∇∇u,
                a float or with shape [n_elem].
            differentiable_parameters: Explicit parameter(s) to differentiate
                through implicit Newton/sparse solves. Accepts either a single
                tensor or an iterable of tensors. A tensor that requires grad
                and enters the residual must be listed.

        Returns:
            Tuple of displacement, internal force, flux, gradient, and material
                state. If return_intermediate is True, each tensor includes an
                increment dimension as the leading axis.
        """
        increments = torch.tensor([0.0, 1.0]) if increments is None else increments
        if increments[0] != 0.0:
            raise ValueError("increments must start at 0, the unloaded state.")

        # Number of increments
        N = len(increments)

        # Viscous stabilization: the element mass it damps with, the substep the
        # cached tangent was built for, and the work it dissipates.
        m = self.integrate_mass() if alpha > 0.0 else None
        k_step = 0.0
        energy = torch.zeros(())
        self.stabilization_energy = torch.zeros(N)

        # Second gradient regularization, constant for a given mesh
        k_hess = (
            None if hessian_modulus is None else self.integrate_hessian(hessian_modulus)
        )

        # Determine differentiable dependencies for this solve call.
        if differentiable_parameters is None:
            differentiable_parameters = ()
        elif isinstance(differentiable_parameters, torch.Tensor):
            differentiable_parameters = (differentiable_parameters,)
        else:
            differentiable_parameters = tuple(differentiable_parameters)

        track_parameter_gradients = any(
            param.requires_grad for param in differentiable_parameters
        )

        # Null space rigid body modes for AMG preconditioner
        null_space = self.near_null_space()

        # Indexes of constrained degrees of freedom
        con = torch.nonzero(self.constraints.ravel(), as_tuple=False).ravel()

        # Initialize variables to be computed, without the integration point axis
        # where its average is all that is returned
        ip = () if aggregate_integration_points else (self.n_int,)
        u = torch.zeros(N, self.n_nod, self.n_dof_per_node)
        f = torch.zeros(N, self.n_nod, self.n_dof_per_node)
        flux = torch.zeros(N, *ip, self.n_elem, *self.n_flux)
        grad = torch.zeros(N, *ip, self.n_elem, *self.n_flux)
        grad[...] = self.initial_grad
        state = torch.zeros(N, *ip, self.n_elem, self.n_state)

        newton = (
            f"rtol {rtol:.0e} | atol {atol:.0e} | <={max_iter} it"
            + (" | finite strain" if self.finite_strain else "")
            + (f" | stabilized alpha={alpha:g}" if alpha > 0.0 else "")
            + (" | regularized" if hessian_modulus is not None else "")
        )
        # Resolved once here, from what the model knows about its own tangent.
        solve_method = resolve_method(self.n_dofs, method, self.symmetric_tangent)
        dev = device or self.nodes.device.type
        model = f"{type(self).__name__} | {self.n_elem:,} elem | {self.n_dofs:,} dof"
        report = solve_report(verbose, model, solve_method, preconditioner, dev, newton)

        # Initialize global stiffness matrix
        self.K = torch.empty(0)

        # Initialize field variable increment
        du = torch.zeros(self.n_nod, self.n_dof_per_node).ravel()

        # Running state, advanced by substeps and stored at requested increments
        u_cur = u[0].clone()
        f_cur = f[0].clone()
        grad_cur = torch.zeros(self.n_int, self.n_elem, *self.n_flux)
        grad_cur[...] = self.initial_grad
        flux_cur = torch.zeros(self.n_int, self.n_elem, *self.n_flux)
        state_cur = torch.zeros(self.n_int, self.n_elem, self.n_state)

        # Pseudo time and the fraction of an increment attempted per substep, both
        # carried across increments. A fraction rescales to each increment's span.
        lam = float(increments[0])
        step_frac = 1.0

        # Incremental loading with automatic cutback
        for n in range(1, N):
            target = float(increments[n])
            report.begin(n, target)

            span = target - lam
            direction = math.copysign(1.0, span)
            step_size = step_frac * abs(span)
            min_step = abs(span) * cutback_factor**max_cutbacks

            while abs(target - lam) > 1e-12 * max(1.0, abs(target)):
                # Never step past the requested increment
                step = direction * min(step_size, abs(target - lam))

                # Load at the end of the substep, and the substep's increments
                F_ext = (lam + step) * self._neumann.ravel()
                DU = step * self._dirichlet.ravel()
                de0 = step * self._external_gradient

                # Element viscous stiffness for this substep. A linear model caches
                # K, which holds the last one, so a new substep size rebuilds it.
                k_visc = None if m is None else alpha / abs(step) * m
                if k_visc is not None and abs(step) != k_step:
                    self.K = torch.empty(0)
                k_step = abs(step)

                # State the adjoint differentiates against to chain sensitivities
                # across substeps. The solver saves it for backward while the
                # running state is replaced below, so tracking needs a clone.
                keep = Tensor.clone if track_parameter_gradients else Tensor.detach
                prev = tuple(keep(x) for x in (u_cur, grad_cur, flux_cur, state_cur))

                # Solve for increment using Newton-Raphson method
                try:
                    du = newton_solve(
                        partial(self._residual, F_ext, DU, de0, k_visc, k_hess, con),
                        du.detach(),
                        null_space,
                        max_iter,
                        rtol,
                        atol,
                        stol,
                        self.symmetric_tangent,
                        report,
                        solve_method,
                        preconditioner,
                        device,
                        *prev,
                        None,
                        *differentiable_parameters,
                    )
                except ConvergenceError as err:
                    # Cut the substep back and retry from the same state
                    step_size = cutback_factor * abs(step)
                    if step_size < min_step:
                        raise ConvergenceError(
                            f"Newton-Raphson did not converge in increment {n} "
                            f"after {max_cutbacks} cutbacks."
                        ) from err
                    report.cutback()
                    du = cutback_factor * du
                    continue

                # Evaluate converged state. Tangent not needed (compute_stiffness=False)
                du_eval = du.clone()
                du_eval[con] = DU[con]
                _, f_i, grad_cur, flux_cur, state_cur = self.integrate_material(
                    u_cur,
                    grad_cur,
                    flux_cur,
                    state_cur,
                    du_eval,
                    de0,
                    max_iter,
                    compute_stiffness=False,
                )
                F_int = self.assemble_rhs(f_i)

                # Viscous forces balance the loads and their work is dissipated
                if k_visc is not None:
                    du_e = du_eval.view(-1, self.n_dof_per_node)[self.elements]
                    f_v = torch.einsum("...ij,...j->...i", k_visc, du_e.flatten(1))
                    F_v = self.assemble_rhs(f_v)
                    F_int = F_int + F_v
                    energy = energy + torch.dot(du_eval, F_v).detach()

                f_cur = F_int.reshape((-1, self.n_dof_per_node))
                u_cur = u_cur + du_eval.reshape((-1, self.n_dof_per_node))

                # Regularization forces of the total field
                if k_hess is not None:
                    u_e = u_cur[self.elements].flatten(1)
                    f_h = self.assemble_rhs(torch.einsum("eij,ej->ei", k_hess, u_e))
                    f_cur = f_cur + f_h.view_as(f_cur)
                du = du_eval

                # The adjoint term of an undeclared leaf vanishes if all DOFs are fixed
                if n == 1 and track_parameter_gradients and len(con) < self.n_dofs:
                    check_declared((u_cur, f_cur, F_ext), differentiable_parameters)

                # Accept the substep and grow the next one. Growth applies to
                # the size the solver asked for, not to `step`, which is clipped
                # to land on the increment and would shrink the substep for good.
                lam += step
                if not math.isclose(step_size, abs(span)):
                    report.growth()  # not already spanning the whole increment
                step_size = min(growth_factor * step_size, abs(span))

            # Carry the achieved fraction into the next increment
            step_frac = min(step_size / abs(span), 1.0) if span != 0.0 else 1.0

            # Store the results at the requested increment, if it is returned
            if return_intermediate or n == N - 1:
                u[n] = u_cur
                f[n] = f_cur
                # The material works in the first Piola stress, converted before
                # averaging over the integration points.
                stress = flux_cur
                if isinstance(self.material, MechanicsMaterial) and self.finite_strain:
                    stress = self.material.cauchy(flux_cur, grad_cur, state_cur)
                fields = (stress, grad_cur, state_cur)
                if aggregate_integration_points:
                    fields = [x.mean(dim=0) for x in fields]
                flux[n], grad[n], state[n] = fields
            self.stabilization_energy[n] = energy

            report.end()

        report.close()

        flux, grad = flux.squeeze((-2, -1)), grad.squeeze((-2, -1))
        if not track_parameter_gradients:
            u, f, flux, grad, state = (x.detach() for x in (u, f, flux, grad, state))
        if not return_intermediate:
            u, f, flux, grad, state = (x[-1] for x in (u, f, flux, grad, state))
        return u, f, flux, grad, state


class Mechanics(FEM, ABC):
    """Base class for solid and structural mechanics formulations.

    Total Lagrangian throughout: `grad` is the deformation gradient, forces
    integrate the first Piola stress over the reference configuration, and
    `solve(...)` reports the Cauchy stress. Only a `finite_strain` material is
    geometrically nonlinear.
    """

    @property
    def n_dof_per_node(self) -> int:
        return self.nodes.shape[1]

    @property
    def initial_grad(self) -> Tensor:
        return torch.eye(self.n_flux[0])

    @property
    def forces(self) -> Tensor:
        """Applied external nodal forces with shape [n_nod, n_dof_per_node]."""
        return self._neumann

    @forces.setter
    def forces(self, value: Tensor):
        if not value.shape == (self.n_nod, self.n_dof_per_node):
            raise ValueError("Forces must have shape [n_nod, n_dof_per_node].")
        if not torch.is_floating_point(value):
            raise TypeError("Forces must be a floating-point tensor.")
        self._neumann = value.to(self.nodes.device)

    @property
    def displacements(self) -> Tensor:
        """Prescribed nodal displacements with shape [n_nod, n_dof_per_node].

        Values take effect only where `constraints` is True.
        """
        return self._dirichlet

    @displacements.setter
    def displacements(self, value: Tensor):
        if not value.shape == (self.n_nod, self.n_dof_per_node):
            raise ValueError("Displacements must have shape [n_nod, n_dof_per_node].")
        if not torch.is_floating_point(value):
            raise TypeError("Displacements must be a floating-point tensor.")
        self._dirichlet = value.to(self.nodes.device)

    @property
    def ext_strain(self) -> Tensor:
        """External strain increment per element with shape [n_elem, d, d].

        Used to impose macroscopic strains, e.g. in homogenization.
        """
        return self._external_gradient

    @ext_strain.setter
    def ext_strain(self, value: Tensor):
        if not value.shape == (self.n_elem, *self.n_flux):
            raise ValueError("External strain must have shape [n_elem, d, d].")
        if not torch.is_floating_point(value):
            raise TypeError("External strain must be a floating-point tensor.")
        self._external_gradient = value.to(self.nodes.device)

    def compute_h(self, du: Tensor, B: Tensor) -> Tensor:
        """Displacement gradient increment from the nodal increment of the elements."""
        du = du.reshape(self.n_elem, -1, self.n_flux[0]).transpose(-1, -2)
        return du @ B.transpose(-1, -2)

    def compute_bcb(self, B: Tensor, ddsdde: Tensor) -> Tensor:
        """Material tangent transformed by the gradient operators."""
        return torch.einsum("...Jp,...iJkL,...Lq->...piqk", B, ddsdde, B)

    def integrate_material(
        self,
        u_prev: Tensor,
        grad_prev: Tensor,
        flux_prev: Tensor,
        state_prev: Tensor,
        du: Tensor,
        de0: Tensor,
        iter: int,
        compute_stiffness: bool = True,
    ) -> tuple[Tensor | None, Tensor, Tensor, Tensor, Tensor]:
        """
        Integrate mechanics material response over all integration points.

        Args:
            u_prev: Nodal displacement field at previous converged step.
            grad_prev: Deformation gradient at previous step
                [n_int, n_elem, *n_flux].
            flux_prev: Stress tensor at previous step [n_int, n_elem, *n_flux].
            state_prev: Internal variables at previous step
                [n_int, n_elem, n_state].
            du: Displacement increment used for the current Newton evaluation.
            de0: External strain-like increment per element.
            iter: Newton iteration index.
            compute_stiffness: If True, compute and return element stiffness k.
                When only forces are needed, pass False to avoid allocating the
                large k tensor.

        Returns:
            k: Element stiffness contributions (None when compute_stiffness is False).
            f: Element internal nodal forces.
            grad_new: Updated deformation gradient.
            flux_new: Updated stress tensor.
            state_new: Updated internal material state.
        """

        # Gather the displacement increment onto the nodes of the elements
        du = du.view(-1, self.n_dof_per_node)[self.elements]

        # Initialize nodal force and stiffness
        n_dof = self.n_dof_per_node * self.etype.nodes
        need_k = compute_stiffness and (
            self.K.numel() == 0 or self.n_state != 0 or self.finite_strain
        )
        f = torch.zeros(self.n_elem, n_dof, device=du.device)
        k = None

        # Initialize output for new state
        grad_new = torch.zeros_like(grad_prev)
        flux_new = torch.zeros_like(flux_prev)
        state_new = torch.zeros_like(state_prev)

        assert isinstance(self.material, MechanicsMaterial)

        # Compute gradient operators
        _, B, detJ = self.eval_shape_functions(self.etype.ipoints)

        for i, w in enumerate(self.etype.iweights):
            # Compute displacement gradient increment (Batch, Spatial, Material)
            H_inc = self.compute_h(du, B[i])

            # Current deformation gradient for this Newton evaluation.
            F_new = grad_prev[i] + H_inc

            # Evaluate material response
            P, alpha, ddsdde = self.material.step(
                H_inc,
                grad_prev[i],
                flux_prev[i],
                state_prev[i],
                de0,
                self.char_lengths,
                iter,
            )

            # Store updated deformation gradient
            grad_new[i] = F_new

            # Store the stress the material works in, converted on reporting
            flux_new[i] = P

            # Store new state
            state_new[i] = alpha

            # Compute element internal forces
            force_contrib = self.compute_f(detJ[i], B[i], P)
            f += w * force_contrib.reshape(-1, n_dof)

            # Compute element stiffness matrix.
            if need_k:
                # Weight of each element at this integration point
                dV = self.compute_k(detJ[i], torch.ones(self.n_elem, 1, 1)).mul_(w)
                if k is None:
                    k = torch.zeros(self.n_elem, n_dof, n_dof, device=du.device)
                chunk = 2**15  # elements per call
                for start in range(0, self.n_elem, chunk):
                    c = slice(start, start + chunk)
                    bcb = self.compute_bcb(B[i][c], ddsdde[c])
                    k[c].view(bcb.shape).addcmul_(bcb, dV[c][..., None, None])

        return k, f, grad_new, flux_new, state_new

    def solve_arc_length(
        self,
        load_increment: float,
        max_steps: int,
        max_load: float | None = None,
        max_displacement: float | None = None,
        constraint: Literal["cylindrical", "spherical"] = "cylindrical",
        max_iter: int = 10,
        rtol: float = 1e-8,
        atol: float = 1e-6,
        stol: float = 1e-10,
        cutback_factor: float = 0.5,
        growth_factor: float = 1.1,
        max_cutbacks: int = 10,
        verbose: bool = False,
        device: str | None = None,
        aggregate_integration_points: bool = True,
        differentiable_parameters: Tensor | Iterable[Tensor] | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Trace the equilibrium path of a load factor scaling `forces`.

        Each step solves for the displacement increment and the total load factor
        `[du; λ]` under the cylindrical constraint `du·du = Δs²` or the spherical
        one `du·du + Δλ² t₀·t₀ = Δs²`, so the path is followed through limit points
        and snap-backs. The unloaded tangent `t₀ = K₀⁻¹f` gives the load term the
        units of displacement. The predictor follows the current tangent `K⁻¹f` in
        the direction of the previous step. As in Abaqus Riks, Δs follows from the
        first predictor for the given first load increment. The bordered tangent
        is not symmetric, so the linear solves are direct. Gradients are those of
        the path for the cutbacks and predictor directions taken.

        Args:
            load_increment: Load factor increment of the first step, which sets
                the step length Δs, also the largest one.
            max_steps: Number of steps after which the path ends.
            max_load: Load factor magnitude at which the path ends early.
            max_displacement: Largest displacement component magnitude at which
                the path ends early.
            constraint: Arc-length constraint, "cylindrical" or "spherical".
            max_iter: Maximum Newton iterations before a step is cut back.
            rtol: Relative residual tolerance for Newton convergence.
            atol: Absolute residual tolerance for Newton convergence.
            stol: Tolerance used by iterative linear solvers.
            cutback_factor: Factor applied to Δs after a Newton solve failed to
                converge.
            growth_factor: Factor applied to Δs after a Newton solve converged,
                capped at the first Δs.
            max_cutbacks: Number of successive cutbacks accepted within a step
                before the solve is given up.
            verbose: If True, reports the solver configuration and a table of
                per-step progress.
            device: Optional device hint for the linear solver backend.
            aggregate_integration_points: If True, averages flux, gradient, and
                state over integration points.
            differentiable_parameters: Explicit parameter(s) to differentiate
                through implicit Newton/sparse solves. Accepts either a single
                tensor or an iterable of tensors. A tensor that requires grad
                and enters the residual must be listed.

        Returns:
            Tuple of displacement, internal force, flux, gradient, material state
                and load factor, each with the step as the leading axis, starting
                at the unloaded state.
        """
        if self._dirichlet.any() or self._external_gradient.any():
            raise ValueError(
                "Arc-length steps scale forces only, not prescribed displacements "
                "or external strains."
            )
        if constraint not in ("cylindrical", "spherical"):
            raise ValueError(f"Unknown arc-length constraint '{constraint}'.")

        if differentiable_parameters is None:
            differentiable_parameters = ()
        elif isinstance(differentiable_parameters, torch.Tensor):
            differentiable_parameters = (differentiable_parameters,)
        else:
            differentiable_parameters = tuple(differentiable_parameters)
        track = any(param.requires_grad for param in differentiable_parameters)
        keep = Tensor.clone if track else Tensor.detach

        con = torch.nonzero(self.constraints.ravel(), as_tuple=False).ravel()
        f_hat = torch.where(self.constraints.ravel(), 0.0, self._neumann.ravel())
        if not f_hat.any():
            raise ValueError("Arc-length steps need non-zero forces to scale.")
        zero = torch.zeros(self.n_dofs)
        de0 = torch.zeros_like(self._external_gradient)

        def arc(
            du: Tensor, dlam: Tensor, ds: Tensor, b: Tensor
        ) -> tuple[Tensor, Tensor, Tensor]:
            # Constraint `du·du + b Δλ² = Δs²` and its gradients in du and λ
            return (du @ du + b * dlam**2 - ds**2) / (2 * ds), du / ds, b * dlam / ds

        def residual(
            ds: Tensor, b: Tensor, z: Tensor, i: int, prev: tuple, tangent: bool = True
        ) -> tuple[Tensor, Tensor | None]:
            # The last step's λ comes in `prev` so its gradient reaches earlier steps
            du, lam = z[:-1], z[-1]
            r, K = self._residual(
                zero, zero, de0, None, None, con, du, i, prev[:4], tangent
            )
            g, row, corner = arc(du, lam - prev[4], ds, b)
            res = torch.cat([r - lam * f_hat, g[None]])
            return res, border(K, -f_hat, row, corner) if tangent else None

        newton = (
            f"rtol {rtol:.0e} | atol {atol:.0e} | <={max_iter} it"
            + (" | finite strain" if self.finite_strain else "")
            + f" | {constraint} | load increment {load_increment:g}"
        )
        dev = device or self.nodes.device.type
        model = f"{type(self).__name__} | {self.n_elem:,} elem | {self.n_dofs:,} dof"
        report = solve_report(
            verbose, model, "direct", None, dev, newton, label="Step", unit="steps"
        )

        # Running state, stored after each step
        u_cur = torch.zeros(self.n_nod, self.n_dof_per_node)
        f_cur = torch.zeros(self.n_nod, self.n_dof_per_node)
        grad_cur = torch.zeros(self.n_int, self.n_elem, *self.n_flux)
        grad_cur[...] = self.initial_grad
        flux_cur = torch.zeros(self.n_int, self.n_elem, *self.n_flux)
        state_cur = torch.zeros(self.n_int, self.n_elem, self.n_state)
        lam = torch.zeros(())
        steps = [(u_cur, f_cur, flux_cur, grad_cur, state_cur, lam)]

        self.K = torch.empty(0)
        ds = ds_max = 0.0
        ds_first = b = torch.zeros(())
        du_prev = None
        for n in range(1, max_steps + 1):
            report.begin(n, float(lam.detach()))

            # Tangent at the last converged state, from its final Newton iteration
            if self.K.numel() == 0:
                prev = (u_cur, grad_cur, flux_cur, state_cur)
                self._residual(zero, zero, de0, None, None, con, zero, 0, prev)
            t = sparse_solve(
                self.K.detach(), f_hat.detach(), None, stol, device, "direct"
            )[0]
            if n == 1:
                # Δs and b carry the gradient of the first tangent into every step
                t0 = differentiable_sparse_solve(
                    self.K, f_hat, None, stol, device, "direct"
                )
                if constraint == "spherical":
                    b = t0 @ t0
                ds_first = load_increment * (t0 @ t0 + b).sqrt()
                ds = ds_max = float(ds_first.detach())
            sign = 1.0 if du_prev is None or t @ du_prev >= 0.0 else -1.0
            t = torch.cat([t, torch.ones(1)]) / (t @ t + b.detach()).sqrt()
            z0 = torch.cat([torch.zeros(self.n_dofs), lam.detach()[None]])

            prev = tuple(keep(x) for x in (u_cur, grad_cur, flux_cur, state_cur, lam))
            for cutbacks in range(max_cutbacks + 1):
                try:
                    z = newton_solve(
                        partial(residual, ds_first * (ds / ds_max), b),
                        z0 + sign * ds * t,
                        torch.empty(0),
                        max_iter,
                        rtol,
                        atol,
                        stol,
                        False,
                        report,
                        "direct",
                        None,
                        device,
                        *prev,
                        *differentiable_parameters,
                    )
                    break
                except ConvergenceError as err:
                    if cutbacks == max_cutbacks:
                        raise ConvergenceError(
                            f"Newton-Raphson did not converge in arc-length step "
                            f"{n} after {max_cutbacks} cutbacks."
                        ) from err
                    report.cutback()
                    ds *= cutback_factor

            # Evaluate converged state. Tangent not needed (compute_stiffness=False)
            du = z[:-1].clone()
            du[con] = 0.0
            _, f_i, grad_cur, flux_cur, state_cur = self.integrate_material(
                u_cur,
                grad_cur,
                flux_cur,
                state_cur,
                du,
                de0,
                max_iter,
                compute_stiffness=False,
            )
            f_cur = self.assemble_rhs(f_i).view_as(u_cur)
            u_cur = u_cur + du.view_as(u_cur)
            lam = z[-1]
            du_prev = du.detach()
            steps.append((u_cur, f_cur, flux_cur, grad_cur, state_cur, lam))

            # The adjoint term of an undeclared leaf vanishes if all DOFs are fixed
            if n == 1 and track and len(con) < self.n_dofs:
                check_declared((u_cur, f_cur, lam), differentiable_parameters)

            if ds < ds_max:
                report.growth()
                ds = min(growth_factor * ds, ds_max)

            # The row reports the load factor the step reached
            report.value = float(lam.detach())
            report.end()
            if max_load is not None and abs(lam) >= max_load:
                break
            if max_displacement is not None and u_cur.abs().max() >= max_displacement:
                break

        report.close()

        u, f, flux, grad, state, lam = (torch.stack(x) for x in zip(*steps))
        # The material works in the first Piola stress, converted before averaging
        # over the integration points.
        if isinstance(self.material, MechanicsMaterial) and self.finite_strain:
            flux = self.material.cauchy(flux, grad, state)
        if aggregate_integration_points:
            flux, grad, state = (x.mean(dim=1) for x in (flux, grad, state))
        flux, grad = flux.squeeze((-2, -1)), grad.squeeze((-2, -1))
        if not track:
            u, f, flux, grad, state = (x.detach() for x in (u, f, flux, grad, state))
        return u, f, flux, grad, state, lam if track else lam.detach()

    def solve_modes(self, n_modes: int) -> tuple[Tensor, Tensor]:
        """Compute the natural frequencies and mode shapes.

        Solves the generalized eigenvalue problem

        $$\\mathbf{K}\\boldsymbol{\\phi} = \\omega^2 \\mathbf{M}\\boldsymbol{\\phi}$$

        Gradients follow from plain autograd, without `differentiable_parameters`.

        Args:
            n_modes: Number of eigenpairs to compute.

        Returns:
            Tuple ``(omega_sq, modes)`` where ``omega_sq`` has shape
                ``[n_modes]`` (squared angular frequencies, differentiable) and
                ``modes`` has shape ``[n_modes, n_nod, n_dof_per_node]`` (detached).
                The gradients hold for distinct eigenvalues only, not repeated ones.
        """
        con = torch.nonzero(self.constraints.ravel(), as_tuple=False).ravel()
        free_indices = torch.nonzero(~self.constraints.ravel(), as_tuple=False).ravel()

        k = self.k0()
        K = self.assemble_matrix(k, con)

        m = self.integrate_mass()
        M = self.assemble_matrix(m, con)

        # free_indices restricts eigsh to the free-DOF subspace to avoid
        # spurious eigenvalues from the K_ii = M_ii = 1 penalty on constrained
        # DOFs.  Gradients still flow through the full K and M.
        omega_sq, phis = differentiable_modal_eigsolve(
            K, M, n_modes, free_indices=free_indices
        )

        modes = phis.T.reshape(n_modes, self.n_nod, self.n_dof_per_node)
        return omega_sq, modes

    def solve_harmonic(
        self,
        omega: float | Tensor,
        loss_factor: float | Tensor = 0.0,
        rayleigh: tuple[float, float] | None = None,
        stol: float = 1e-10,
        method: Literal["direct", "bicgstab"] = "direct",
        preconditioner: Literal["amg", "jacobi", "none"] | None = None,
        device: str | None = None,
    ) -> Tensor:
        r"""Solve the steady-state response to a harmonic load.

        Solves the dynamic stiffness equation

        $$\left(\mathbf{K} - \Omega^2 \mathbf{M} + i \Omega \mathbf{C}\right)
        \cdot \mathbf{U} = \mathbf{f}$$

        for the complex displacement amplitudes $\mathbf{U}$ under the load
        $\mathbf{f} e^{i \Omega t}$ of `forces` at each excitation frequency
        $\Omega$. The system is solved as a real block system of twice the size,
        without modal truncation. Constrained degrees of freedom are held at
        zero, whatever `displacements` prescribes.

        Gradients follow from plain autograd, without `differentiable_parameters`.

        Args:
            omega: Excitation angular frequencies in rad per time, a scalar or
                with shape [n_freq].
            loss_factor: Structural loss factor $\eta$, which adds the imaginary
                stiffness $i \eta \mathbf{K}$.
            rayleigh: Rayleigh damping parameters `(alpha, beta)` of
                $\mathbf{C} = \alpha \mathbf{M} + \beta \mathbf{K}$.
            stol: Tolerance used by iterative linear solvers.
            method: Linear solver method. The system is indefinite above the
                first natural frequency and not symmetric, which rules out
                `"cg"`. `"bicgstab"` saves memory on a large model below it.
            preconditioner: Preconditioner for an iterative method, chosen by
                device and available backends when omitted.
            device: Optional device hint for the linear solver backend.

        Returns:
            Complex displacement amplitudes with shape [n_freq, n_nod,
                n_dof_per_node], without the leading axis for a scalar `omega`.
        """
        omega = torch.as_tensor(omega, dtype=torch.get_default_dtype())
        if (omega < 0.0).any():
            raise ValueError("Excitation frequencies must be non-negative.")

        con = torch.nonzero(self.constraints.ravel(), as_tuple=False).ravel()
        diag_con = self.diag_map[con]
        k_e = self.k0()
        m_e = self.integrate_mass()

        val_k = self.assemble_matrix(k_e, con).values()
        val_m = self.assemble_matrix(m_e, con).values()

        # Viscous Rayleigh damping contribution: C = alpha * M + beta * K
        val_c = None
        if rayleigh is not None:
            alpha, beta = rayleigh
            val_c = alpha * val_m + beta * val_k

        # Right-hand side force vector
        f_vec = self.forces.ravel().clone()
        f_vec[con] = 0.0
        b_block = torch.cat([f_vec, torch.zeros_like(f_vec)])

        # Block COO indices (static across frequencies)
        N = self.n_dofs
        row_idx = torch.repeat_interleave(
            torch.arange(N, device=k_e.device), self.crow.diff()
        )
        rows = torch.cat([row_idx, row_idx, row_idx + N, row_idx + N])
        cols = torch.cat([self.col, self.col + N, self.col, self.col + N])
        indices = torch.stack([rows, cols], dim=0)

        squeeze_freq = omega.ndim == 0
        w = omega.reshape(-1)
        results = []

        for Om in w:
            # Real dynamic stiffness: K - Omega^2 * M
            val_R = (val_k - (Om**2) * val_m).clone()
            val_R[diag_con] = 1.0

            # Imaginary impedance: Omega * C + eta * K
            if val_c is not None:
                val_I = (Om * val_c).clone()
            else:
                val_I = torch.zeros_like(val_k)

            if isinstance(loss_factor, Tensor) or loss_factor != 0.0:
                val_I = val_I + loss_factor * val_k

            val_I[diag_con] = 0.0

            vals = torch.cat([val_R, -val_I, val_I, val_R])
            with torch.sparse.check_sparse_tensor_invariants(False):
                A_block = torch.sparse_coo_tensor(indices, vals, size=(2 * N, 2 * N))

            u_block = differentiable_sparse_solve(
                A_block,
                b_block,
                stol=stol,
                device=device,
                method=method,
                preconditioner=preconditioner,
            )
            u_R = u_block[:N]
            u_I = u_block[N:]
            u_complex = torch.complex(u_R, u_I).reshape(self.n_nod, self.n_dof_per_node)
            results.append(u_complex)

        out = torch.stack(results, dim=0)
        return out[0] if squeeze_freq else out


class Heat(FEM, ABC):
    """Base class for steady and transient heat conduction formulations."""

    supports_finite_strain = False

    @property
    def n_dof_per_node(self) -> int:
        return 1

    @property
    def n_flux(self) -> list[int]:
        """Heat flux tensor shape per integration point."""
        return [1, self.n_dim]

    @property
    def initial_grad(self) -> Tensor:
        return torch.zeros(1)

    @property
    def heat_flux(self) -> Tensor:
        """Applied external nodal heat sources with shape [n_nod, 1]."""
        return self._neumann

    @heat_flux.setter
    def heat_flux(self, value: Tensor):
        if not value.shape == (self.n_nod, 1):
            raise ValueError("Heat flux must have shape [n_nod, 1].")
        if not torch.is_floating_point(value):
            raise TypeError("Heat flux must be a floating-point tensor.")
        self._neumann = value.to(self.nodes.device)

    @property
    def temperatures(self) -> Tensor:
        """Prescribed nodal temperatures with shape [n_nod, 1].

        Values take effect only where `constraints` is True.
        """
        return self._dirichlet

    @temperatures.setter
    def temperatures(self, value: Tensor):
        if not value.shape == (self.n_nod, self.n_dof_per_node):
            raise ValueError("Temperatures must have shape [n_nod, 1].")
        if not torch.is_floating_point(value):
            raise TypeError("Temperatures must be a floating-point tensor.")
        self._dirichlet = value.to(self.nodes.device)

    def convection(self, mask: Tensor, h: float | Tensor, T_inf: float | Tensor):
        """Add convection to ambient, `q = h (T - T_inf)`, on a boundary surface.

        The surface is selected like a surface or line load, and a planar edge
        includes the thickness. Each call adds a surface, applied in full at every
        increment.

        Args:
            mask: Boolean nodal mask with shape [n_nod] selecting the surface.
            h: Heat transfer coefficient per unit area, a float or per facet.
            T_inf: Ambient temperature, a float or per facet.
        """
        h = torch.as_tensor(h, dtype=self.nodes.dtype).reshape(-1, 1, 1)
        T_inf = torch.as_tensor(T_inf, dtype=self.nodes.dtype).reshape(-1, 1)
        self._add_robin(mask, h, T_inf)

    def integrate_material(
        self,
        u_prev: Tensor,
        grad_prev: Tensor,
        flux_prev: Tensor,
        state_prev: Tensor,
        du: Tensor,
        de0: Tensor,
        iter: int,
        compute_stiffness: bool = True,
    ) -> tuple[Tensor | None, Tensor, Tensor, Tensor, Tensor]:
        """Integrate thermal constitutive response over all integration points.

        Args:
            u_prev: Previous nodal temperature field.
            grad_prev: Previous temperature gradient
                [n_int, n_elem, n_dof_per_node, n_dim].
            flux_prev: Previous heat flux
                [n_int, n_elem, n_dof_per_node, n_dim].
            state_prev: Previous internal variables [n_int, n_elem, n_state].
            du: Temperature increment for the current Newton evaluation.
            de0: Always zero. A heat model imposes no external gradient.
            iter: Newton iteration index.

        Returns:
            k: Element conductivity contributions.
            f: Element internal nodal heat-flux vector contributions.
            grad_new: Updated temperature gradient.
            flux_new: Updated heat flux.
            state_new: Updated internal material state.
        """

        # Reshape temperature increment
        du = du.view(-1, self.n_dof_per_node)[self.elements].reshape(
            self.n_elem, -1, self.n_dof_per_node
        )

        # Initialize nodal heat fluxes and conductivity matrix
        n_dof = self.n_dof_per_node * self.etype.nodes
        need_k = compute_stiffness and (self.K.numel() == 0 or self.n_state != 0)
        f = torch.zeros(self.n_elem, n_dof, device=du.device)
        k = torch.zeros(self.n_elem, n_dof, n_dof, device=du.device) if need_k else None

        assert isinstance(self.material, HeatMaterial)

        grad_new = []
        flux_new = []
        state_new = []

        # Compute gradient operators
        _, B, detJ = self.eval_shape_functions(self.etype.ipoints)

        for i, w in enumerate(self.etype.iweights):
            # Compute temperature gradient increment
            temp_grad_inc = torch.einsum("...ij,...jk->...ki", B[i], du)
            # Update temperature gradient
            grad_new.append(grad_prev[i] + temp_grad_inc)

            # Evaluate material response
            flux_i, state_i, ddfddg = self.material.step(
                temp_grad_inc,
                grad_prev[i],
                flux_prev[i],
                state_prev[i],
                self.char_lengths,
                iter,
            )
            flux_new.append(flux_i)
            state_new.append(state_i)

            # Compute element internal forces
            force_contrib = self.compute_f(detJ[i], B[i], flux_i)
            f -= w * force_contrib.reshape(-1, n_dof)

            # Compute element stiffness matrix
            if need_k:
                assert k is not None
                BCB = torch.einsum("...ij,...iN,...jM->...NM", ddfddg, B[i], B[i])
                k -= self.compute_k(detJ[i], BCB.reshape(-1, n_dof, n_dof)).mul_(w)

        # Robin terms, linear in the temperature of their parent elements
        elems, k_r, f_r, _ = self._robin
        if len(elems):
            T = u_prev.reshape(-1, 1)[self.elements[elems]] + du[elems]
            f.index_add_(0, elems, torch.einsum("enm,em->en", k_r, T.flatten(1)) - f_r)
            if k is not None:
                k.index_add_(0, elems, k_r)

        return (
            k,
            f,
            torch.stack(grad_new),
            torch.stack(flux_new),
            torch.stack(state_new),
        )

    def time_integration(
        self,
        t_output: Tensor | None = None,
        delta_t: float = 1.0e-1,
        max_iter: int = 100,
        verbose: bool = False,
        rtol: float = 1e-8,
        atol: float = 1e-6,
        stol: float = 1e-10,
        device: str | None = None,
        method: Literal["direct", "cg", "bicgstab"] | None = None,
        preconditioner: Literal["amg", "jacobi", "none"] | None = None,
        aggregate_integration_points: bool = True,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        """Integrate the heat equation in time with implicit increments.

        Starts at t=0 from `temperatures` as the initial condition on every node,
        then advances to each requested output time using internal steps of at
        most `delta_t`, holding the constrained nodes at their temperatures.
        The time steps are unrolled, so every tensor that requires grad receives
        its gradient.

        Args:
            t_output: Requested output times. Results are returned at exactly
                these times.
            delta_t: Maximum internal time step.
            max_iter: Maximum Newton iterations per time step.
            verbose: If True, reports the solver configuration and a table of
                per-time-step progress.
            rtol: Relative residual tolerance for Newton convergence.
            atol: Absolute residual tolerance for Newton convergence.
            stol: Tolerance used by iterative linear solvers.
            device: Optional device hint for the linear solver backend.
            method: Linear solver method, chosen by size and tangent symmetry
                when omitted.
            preconditioner: Preconditioner for an iterative method, chosen by
                device and available backends when omitted.
            aggregate_integration_points: If True, averages flux, gradient, and
                state over integration points.

        Returns:
            Tuple of temperature, internal vector, heat flux, temperature
            gradient, and material state, each with a leading axis of length
            `len(t_output)`.

        Raises:
            ValueError: If `t_output` is empty, negative, or not increasing.
            ConvergenceError: If Newton iterations do not converge for a time step,
                or the residual becomes NaN or infinite.
        """

        # Validate before self.constraints is modified below.
        t_output = torch.tensor([0.0, 1.0]) if t_output is None else t_output

        if t_output.numel() == 0:
            raise ValueError("t_output must contain at least one time.")
        if t_output.min() < 0.0:
            raise ValueError("t_output must not contain negative times.")
        if (t_output[1:] <= t_output[:-1]).any():
            raise ValueError("t_output must be strictly increasing.")

        # The temperatures are the initial condition, whose heat fluxes and
        # temperature gradients at t=0 follow from the material.
        temp_eq = self._dirichlet
        zeros = torch.zeros(self.n_int, self.n_elem, *self.n_flux)
        _, f_i, temp_grad_eq, heat_flux_eq, alpha_eq = self.integrate_material(
            torch.zeros_like(temp_eq),
            zeros,
            zeros,
            torch.zeros(self.n_int, self.n_elem, self.n_state),
            temp_eq.ravel(),
            self._external_gradient,
            0,
            compute_stiffness=False,
        )
        f_int_eq = self.assemble_rhs(f_i).reshape(-1, self.n_dof_per_node)

        # Knots bound the intervals to subdivide; integration starts at t=0
        # even when it is not requested as an output time.
        knots = t_output
        if knots[0] > 0.0:
            knots = torch.cat((knots.new_zeros(1), knots))

        chunks = [knots[0:1]]
        # Row of the internal grid holding each output time.
        output_rows = [] if t_output[0] > 0.0 else [0]
        row = 0
        for t_start, t_end in pairwise(knots):
            # The tolerance keeps float error in an interval that is an exact
            # multiple of delta_t from adding a spurious substep.
            ratio = ((t_end - t_start) / delta_t).item()
            n_sub = max(1, math.ceil(ratio - 1e-9 * max(1.0, ratio)))
            sub = torch.linspace(t_start.item(), t_end.item(), n_sub + 1)[1:]
            # Restore the exact knot; linspace can miss it by an ulp.
            sub[-1] = t_end
            chunks.append(sub)
            row += n_sub
            output_rows.append(row)

        increments = torch.cat(chunks)
        t_rows = torch.tensor(output_rows)

        dt = increments[1:] - increments[:-1]  # time step sizes

        N_output = len(increments)

        # null space rigid body modes for AMG preconditioner
        null_space = self.near_null_space()

        # Indexes of constrained degrees of freedom
        con = torch.nonzero(self.constraints.ravel(), as_tuple=False).ravel()

        # Initialize variables to be computed
        u = torch.zeros(N_output, self.n_nod, self.n_dof_per_node)
        f = torch.zeros(N_output, self.n_nod, self.n_dof_per_node)
        flux = torch.zeros(N_output, self.n_int, self.n_elem, *self.n_flux)
        grad = torch.zeros(N_output, self.n_int, self.n_elem, *self.n_flux)
        state = torch.zeros(N_output, self.n_int, self.n_elem, self.n_state)

        # fill initial conditions
        u[0] = temp_eq
        f[0] = f_int_eq
        flux[0] = heat_flux_eq.view(self.n_int, self.n_elem, *self.n_flux)
        grad[0] = temp_grad_eq.view(self.n_int, self.n_elem, *self.n_flux)
        state[0] = alpha_eq

        # Initialize stiffness matrix and mass matrix
        self.K = torch.empty(0)
        self.M = torch.empty(0)

        # compute element mass matrices
        m = self.integrate_mass()

        # Initialize temperature increment
        du = torch.zeros(self.n_nod, self.n_dof_per_node).ravel()

        newton = (
            f"rtol {rtol:.0e} | atol {atol:.0e} | <={max_iter} it | dt <= {delta_t:g}"
        )
        # The transient tangent adds the mass matrix, which is symmetric, so the
        # material alone decides, as in `solve`.
        solve_method = resolve_method(self.n_dofs, method, self.symmetric_tangent)
        dev = device or self.nodes.device.type
        model = f"{type(self).__name__} | {self.n_elem:,} elem | {self.n_dofs:,} dof"
        columns = {"label": "Time step", "value": "Time", "unit": "time steps"}
        report = solve_report(
            verbose, model, solve_method, preconditioner, dev, newton, **columns
        )

        # The initial state holds the prescribed temperatures exactly where constrained
        u[0].view(-1)[con] = self._dirichlet.view(-1)[con]

        for n in range(1, N_output):
            u_guess = u[n - 1].clone()
            dt_n = dt[n - 1]
            f_int_old = f[n - 1].clone()

            report.begin(n, float(increments[n]))

            for it in range(max_iter):
                du = u_guess - u[n - 1]
                k, f_int, grad[n], flux[n], state[n] = self.integrate_material(
                    u[n - 1],
                    grad[n - 1],
                    flux[n - 1],
                    state[n - 1],
                    du,
                    self._external_gradient,
                    it,
                )
                f_int = self.assemble_rhs(f_int)
                f_ext = self._neumann.ravel()

                # assemble stiffness and mass matrices, as COO: the sum below
                # and its accumulated gradient need MKL for CSR.
                if k is not None:
                    self.K = self.assemble_matrix(k, con).to_sparse_coo()
                if self.M.numel() == 0:
                    self.M = self.assemble_matrix(m, con).to_sparse_coo()

                f_inertia = self.M @ du

                residual = f_inertia.squeeze(-1) + 0.5 * dt_n * (
                    f_int_old.squeeze(-1) + f_int.squeeze(-1) - 2.0 * f_ext
                )

                residual[con] = 0.0
                res_norm = torch.linalg.norm(residual)

                # save initial residual
                if it == 0:
                    res_norm0 = res_norm

                # Report iteration information
                report.iteration(it, res_norm)

                # The zero guess of a time step does not converge on `atol`
                if res_norm <= rtol * res_norm0 or (it > 0 and res_norm < atol):
                    break

                # A residual that is not finite never converges
                if not torch.isfinite(res_norm):
                    break

                # Compressed here, so the adjoint reaches the COO sum through it
                A = (self.M + 0.5 * dt_n * self.K).to_sparse_csr()
                du, _, iterations = Solve.apply(  # type: ignore
                    A, -residual, null_space, stol, device, solve_method, preconditioner
                )
                report.linear(iterations)

                u_guess = u_guess + du.reshape((-1, self.n_dof_per_node))

            # Final convergence check, which a residual that is not finite fails
            if not (res_norm < rtol * res_norm0 or res_norm < atol):
                raise ConvergenceError("Newton-Raphson iteration did not converge.")

            u[n] = u_guess
            f[n] = f_int.reshape((-1, self.n_dof_per_node))

            report.end()

        report.close()

        # Selecting the requested times rebinds rather than mutating, so what the
        # unrolled graph captured still holds, as in `solve`.
        u, f, flux, grad, state = (x[t_rows] for x in (u, f, flux, grad, state))
        if aggregate_integration_points:
            flux, grad, state = (x.mean(dim=1) for x in (flux, grad, state))
        return u, f, flux.squeeze((-2, -1)), grad.squeeze((-2, -1)), state
