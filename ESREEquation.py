import math
import torch
import torch.nn as nn


class _JacobiStateCoefficientBase(nn.Module):
    """Base class for bounded Jacobi state dynamics and state-dependent coefficients."""

    def __init__(self, T, a_0, a_1, c_0, c_1, kappa, theta, xi_0, sigma_xi,
                 b_0, b_1, D_0, gamma_D, num_time_interval, G=1.0, device="cpu"):
        super(_JacobiStateCoefficientBase, self).__init__()
        self.device = torch.device(device)
        self.dtype = torch.float64

        # Exogenous scalar parameters
        self.T = float(T)
        if self.T <= 0.0:
            raise ValueError(f"Terminal time T must satisfy T > 0, got T = {self.T}")

        self.a_0 = float(a_0)
        self.a_1 = float(a_1)
        self.kappa = float(kappa)
        self.theta = float(theta)
        self.gamma_D = float(gamma_D)
        self.G = float(G)

        xi_0_raw = torch.as_tensor(xi_0, dtype=self.dtype, device=self.device)
        if xi_0_raw.numel() <= 0:
            raise ValueError("Initial state xi_0 must be non-empty")
        self.state_dim = int(xi_0_raw.numel())
        self.xi_0 = float(xi_0_raw.item()) if self.state_dim == 1 else xi_0_raw.reshape(1, self.state_dim)

        if not (0.0 < self.theta < 1.0):
            raise ValueError(f"Long-term mean theta must be in (0, 1), got theta = {self.theta}")
        if self.state_dim == 1:
            if not (0.0 < self.xi_0 < 1.0):
                raise ValueError(f"Initial state xi_0 must be in (0, 1), got xi_0 = {self.xi_0}")
        else:
            if torch.any((self.xi_0 <= 0.0) | (self.xi_0 >= 1.0)):
                raise ValueError("Initial state xi_0 must lie strictly in (0, 1)")
        if not (self.gamma_D > -1.0):
            raise ValueError(f"Diffusion modulation gamma_D must satisfy gamma_D > -1, got gamma_D = {self.gamma_D}")
        if self.G <= 0.0:
            raise ValueError(f"Terminal weight G must satisfy G > 0, got G = {self.G}")

        # Time discretization grid
        self.num_time_interval = int(num_time_interval)
        if self.num_time_interval <= 0:
            raise ValueError("num_time_interval must be a positive integer")
        self.total_time = self.T
        self.delta_t = self.T / self.num_time_interval
        self.sqrt_delta_t = math.sqrt(self.delta_t)

        # Exogenous vector and matrix parameters
        D_0_raw = torch.as_tensor(D_0, dtype=self.dtype, device=self.device)
        if D_0_raw.ndim != 2:
            raise ValueError(f"Baseline diffusion matrix D_0 must be 2D [dim, m_ctrl], got ndim = {D_0_raw.ndim}")
        self.dim, self.m_ctrl = int(D_0_raw.shape[0]), int(D_0_raw.shape[1])
        if self.dim <= 0 or self.m_ctrl <= 0:
            raise ValueError(f"Dimensions of D_0 must be positive integers, got shape ({self.dim}, {self.m_ctrl})")
        if self.m_ctrl > self.dim:
            raise ValueError(
                f"D_0 has shape ({self.dim}, {self.m_ctrl}); m_ctrl cannot exceed dim for full column rank"
            )

        sigma_xi_raw = torch.as_tensor(sigma_xi, dtype=self.dtype, device=self.device)
        if sigma_xi_raw.numel() != self.dim:
            raise ValueError(
                f"Length of sigma_xi ({sigma_xi_raw.numel()}) must equal dim ({self.dim})"
            )

        c_0_raw = torch.as_tensor(c_0, dtype=self.dtype, device=self.device)
        if c_0_raw.numel() != self.dim:
            raise ValueError(
                f"Length of c_0 ({c_0_raw.numel()}) must equal dim ({self.dim})"
            )

        c_1_raw = torch.as_tensor(c_1, dtype=self.dtype, device=self.device)
        if c_1_raw.numel() != self.dim:
            raise ValueError(
                f"Length of c_1 ({c_1_raw.numel()}) must equal dim ({self.dim})"
            )

        b_0_raw = torch.as_tensor(b_0, dtype=self.dtype, device=self.device)
        if b_0_raw.numel() != self.m_ctrl:
            raise ValueError(
                f"Length of b_0 ({b_0_raw.numel()}) must equal m_ctrl ({self.m_ctrl})"
            )

        b_1_raw = torch.as_tensor(b_1, dtype=self.dtype, device=self.device)
        if b_1_raw.numel() != self.m_ctrl:
            raise ValueError(
                f"Length of b_1 ({b_1_raw.numel()}) must equal m_ctrl ({self.m_ctrl})"
            )

        sigma_xi_tensor = sigma_xi_raw.reshape(self.dim, 1)
        c_0_tensor = c_0_raw.reshape(self.dim, 1)
        c_1_tensor = c_1_raw.reshape(self.dim, 1)
        b_0_tensor = b_0_raw.reshape(self.m_ctrl, 1)
        b_1_tensor = b_1_raw.reshape(self.m_ctrl, 1)
        D_0_tensor = D_0_raw.reshape(self.dim, self.m_ctrl)

        self.register_buffer("sigma_xi", sigma_xi_tensor)
        self.register_buffer("c_0", c_0_tensor)
        self.register_buffer("c_1", c_1_tensor)
        self.register_buffer("b_0", b_0_tensor)
        self.register_buffer("b_1", b_1_tensor)
        self.register_buffer("D_0", D_0_tensor)

        # Feller boundary condition check
        sigma_xi_norm_sq = torch.sum(self.sigma_xi ** 2).item()
        if sigma_xi_norm_sq <= 0.0:
            raise ValueError("Driving vector sigma_xi must satisfy |sigma_xi| > 0")
        feller_bound = 2.0 * self.kappa * min(self.theta, 1.0 - self.theta)
        if feller_bound < sigma_xi_norm_sq - 1e-12:
            raise ValueError(
                f"Feller boundary condition violated: 2 * kappa * min(theta, 1 - theta) = {feller_bound:.6e} "
                f"< |sigma_xi|^2 = {sigma_xi_norm_sq:.6e}"
            )

        # Non-degeneracy condition checks
        c0_norm = torch.norm(self.c_0).item()
        c1_norm = torch.norm(self.c_1).item()
        if c0_norm + c1_norm <= 1e-12:
            raise ValueError("State diffusion coefficients must satisfy |c_0| + |c_1| > 0")
        c0_dot_c1 = torch.sum(self.c_0 * self.c_1).item()
        alpha_modulation = abs(2.0 * self.a_1 + (c1_norm ** 2)) + abs(2.0 * self.a_1 + 2.0 * c0_dot_c1) + (c1_norm ** 2)
        if alpha_modulation <= 1e-12:
            raise ValueError("State modulation alpha(t) must be non-degenerate and non-constant in xi(t)")

        if torch.norm(self.b_1 - self.gamma_D * self.b_0).item() <= 1e-12:
            raise ValueError("Control drift loading must satisfy b_1 != gamma_D * b_0")

        # Full column rank check for D_0
        D0T_D0 = torch.matmul(self.D_0.t(), self.D_0)
        eigvals = torch.linalg.eigvalsh(D0T_D0)
        min_eigval = torch.min(eigvals).item()
        if min_eigval <= 1e-12:
            raise ValueError(
                f"Baseline diffusion matrix D_0 must satisfy rank(D_0) = {self.m_ctrl} (D_0^T D_0 SPD)"
            )

        # Uniform positive definiteness lower bound and projection matrices
        min_mod_factor = min(1.0, 1.0 + self.gamma_D)
        self.delta = (min_mod_factor ** 2) * min_eigval

        D0T_D0_inv = torch.linalg.inv(D0T_D0)
        D0_pinv = torch.matmul(self.D_0, D0T_D0_inv)
        Pi_0_tensor = torch.matmul(D0_pinv, self.D_0.t())

        self.register_buffer("D0T_D0", D0T_D0)
        self.register_buffer("D0T_D0_inv", D0T_D0_inv)
        self.register_buffer("D0_pinv", D0_pinv)
        self.register_buffer("Pi_0", Pi_0_tensor)

    def compute_A(self, xi):
        """Compute state drift coefficient A(xi)."""
        xi_col = xi.reshape(-1, self.state_dim)
        return self.a_0 + self.a_1 * xi_col

    def compute_C(self, xi):
        """Compute state diffusion coefficient vector C(xi)."""
        xi_col = xi.reshape(-1, self.state_dim)
        return self.c_0.t() + xi_col * self.c_1.t()

    def compute_B(self, xi):
        """Compute control drift coefficient vector B(xi)^T."""
        xi_col = xi.reshape(-1, self.state_dim)
        return self.b_0.t() + xi_col * self.b_1.t()

    def compute_alpha_and_beta(self, xi):
        """Compute composite coefficients alpha(xi) and beta(xi)."""
        xi_col = xi.reshape(-1, self.state_dim)
        A_t = self.compute_A(xi_col)
        C_t = self.compute_C(xi_col)
        C_norm_sq = torch.sum(C_t ** 2, dim=1, keepdim=True)
        alpha_t = 2.0 * A_t + C_norm_sq
        beta_t = 2.0 * C_t
        return alpha_t, beta_t

    def compute_eta(self, xi):
        """Compute coupling vector eta(xi)."""
        xi_col = xi.reshape(-1, self.state_dim)
        B_t = self.compute_B(xi_col)
        C_t = self.compute_C(xi_col)
        denom = 1.0 + self.gamma_D * xi_col
        if torch.any(denom <= 0.0):
            raise ValueError("Denominator 1 + gamma_D * xi(t) must remain strictly positive")
        term_B = torch.matmul(B_t, self.D0_pinv.t()) / denom
        term_C = torch.matmul(C_t, self.Pi_0.t())
        return term_B + term_C

    def sample(self, num_sample):
        """Sample Brownian increments dW and bounded Jacobi state paths xi."""
        num_sample = int(num_sample)
        dW = torch.randn(
            (num_sample, self.dim, self.num_time_interval),
            dtype=self.dtype,
            device=self.device
        ) * self.sqrt_delta_t

        xi_trajectory = torch.empty(
            (num_sample, self.state_dim, self.num_time_interval + 1),
            dtype=self.dtype,
            device=self.device
        )
        if self.state_dim == 1:
            xi_curr = torch.full((num_sample, 1), self.xi_0, dtype=self.dtype, device=self.device)
        else:
            xi_curr = self.xi_0.expand(num_sample, self.state_dim).clone()
        xi_trajectory[:, :, 0] = xi_curr

        # Open-interval (0, 1) Jacobi discretization under Feller condition
        sigma_norm_sq = torch.sum(self.sigma_xi ** 2).item()
        sigma_norm = math.sqrt(sigma_norm_sq)
        unit_sigma = self.sigma_xi / sigma_norm
        c_L = self.kappa * self.theta - 0.25 * sigma_norm_sq
        c_R = self.kappa * (1.0 - self.theta) - 0.25 * sigma_norm_sq

        for i in range(self.num_time_interval):
            dW_i = dW[:, :, i]
            dB_i = torch.matmul(dW_i, unit_sigma)

            if torch.any((xi_curr <= 0.0) | (xi_curr >= 1.0)):
                raise RuntimeError("Jacobi state trajectory xi(t) exited open interval (0, 1)")

            one_minus_xi = 1.0 - xi_curr
            diffusion_coeff = torch.sqrt(xi_curr * one_minus_xi) * sigma_norm
            xi_euler = xi_curr + self.kappa * (self.theta - xi_curr) * self.delta_t + diffusion_coeff * dB_i

            # Implicit square-root fallback if Euler step crosses (0, 1) boundary
            low_oob = xi_euler <= 0.0
            high_oob = xi_euler >= 1.0
            if torch.any(low_oob | high_oob):
                xi_next = xi_euler
                if torch.any(low_oob):
                    w_L = torch.sqrt(xi_curr / one_minus_xi)
                    g_L = 0.5 / one_minus_xi
                    A_L = 1.0 + g_L * c_R * self.delta_t
                    B_L = w_L + g_L * sigma_norm * dB_i
                    C_L = g_L * c_L * self.delta_t
                    disc_L = torch.sqrt(B_L * B_L + 4.0 * A_L * C_L)
                    w_L_next = torch.where(
                        B_L >= 0.0,
                        (B_L + disc_L) / (2.0 * A_L),
                        (2.0 * C_L) / (disc_L - B_L)
                    )
                    w_L_sq = w_L_next * w_L_next
                    xi_imp_low = w_L_sq / (1.0 + w_L_sq)
                    xi_next = torch.where(low_oob, xi_imp_low, xi_next)

                if torch.any(high_oob):
                    w_R = torch.sqrt(one_minus_xi / xi_curr)
                    g_R = 0.5 / xi_curr
                    A_R = 1.0 + g_R * c_L * self.delta_t
                    B_R = w_R - g_R * sigma_norm * dB_i
                    C_R = g_R * c_R * self.delta_t
                    disc_R = torch.sqrt(B_R * B_R + 4.0 * A_R * C_R)
                    w_R_next = torch.where(
                        B_R >= 0.0,
                        (B_R + disc_R) / (2.0 * A_R),
                        (2.0 * C_R) / (disc_R - B_R)
                    )
                    w_R_sq = w_R_next * w_R_next
                    eta_imp_high = w_R_sq / (1.0 + w_R_sq)
                    xi_imp_high = 1.0 - eta_imp_high
                    xi_next = torch.where(high_oob, xi_imp_high, xi_next)

                xi_curr = xi_next
            else:
                xi_curr = xi_euler

            xi_trajectory[:, :, i + 1] = xi_curr

        return dW, xi_trajectory


class OriginalESREEquation(_JacobiStateCoefficientBase):
    """Original Extended Stochastic Riccati Equation (ESRE) with nonnegative cone constraints."""

    def __init__(self, T, a_0, a_1, c_0, c_1, kappa, theta, xi_0, sigma_xi,
                 b_0, b_1, D_0, gamma_D, num_time_interval, branch_sign="+", G=1.0, device="cpu"):
        super(OriginalESREEquation, self).__init__(
            T=T, a_0=a_0, a_1=a_1, c_0=c_0, c_1=c_1, kappa=kappa, theta=theta,
            xi_0=xi_0, sigma_xi=sigma_xi, b_0=b_0, b_1=b_1, D_0=D_0, gamma_D=gamma_D,
            num_time_interval=num_time_interval, G=G, device=device
        )

        if branch_sign == "+":
            self.cone_multiplier = -1.0
        elif branch_sign == "-":
            self.cone_multiplier = 1.0
        else:
            raise ValueError("branch_sign must be '+' or '-'")
        self.branch_sign = branch_sign

        self._precompute_nonnegative_cone_solvers()

    def _precompute_nonnegative_cone_solvers(self):
        """Precompute KKT active-set projection and dual operators for the nonnegative cone."""
        m = self.m_ctrl
        num_subsets = 1 << m
        recon_ops = [torch.zeros((m, m), dtype=self.dtype, device=self.device)]
        dual_ops = [torch.eye(m, dtype=self.dtype, device=self.device)]

        I_m = torch.eye(m, dtype=self.dtype, device=self.device)
        for mask_int in range(1, num_subsets):
            active_idx = [j for j in range(m) if (mask_int >> j) & 1]
            idx_t = torch.tensor(active_idx, dtype=torch.long, device=self.device)

            sub_Q = self.D0T_D0.index_select(0, idx_t).index_select(1, idx_t)
            sub_Q_inv = torch.linalg.inv(sub_Q)

            R_mat = torch.zeros((m, m), dtype=self.dtype, device=self.device)
            R_mat[idx_t.unsqueeze(1), idx_t.unsqueeze(0)] = sub_Q_inv
            recon_ops.append(R_mat)

            D_mat = I_m - torch.matmul(self.D0T_D0, R_mat)
            dual_ops.append(D_mat)

        self.register_buffer("cone_recon_ops", torch.stack(recon_ops, dim=0))
        self.register_buffer("cone_dual_ops", torch.stack(dual_ops, dim=0))

    def compute_d_C_and_h_C(self, x):
        """Compute squared distance d_C(x) and quadratic projection term h_C(x) on the mapped cone."""
        x_mat = x.reshape(-1, self.dim)
        w = self.cone_multiplier * torch.matmul(x_mat, self.D_0)

        u_cand = torch.einsum("bm,knm->bkn", w, self.cone_recon_ops)
        dual_cand = torch.einsum("bm,knm->bkn", w, self.cone_dual_ops)

        tol = 1e-11
        feasible = (torch.amin(u_cand, dim=-1) >= -tol) & (torch.amax(dual_cand, dim=-1) <= tol)
        if not torch.all(torch.any(feasible, dim=1)):
            raise RuntimeError("Cone QP KKT feasibility check failed across all 2^m active subsets")

        Qu_cand = torch.einsum("bkm,mn->bkn", u_cand, self.D0T_D0)
        h_cand = 2.0 * torch.sum(w.unsqueeze(1) * u_cand, dim=-1) - torch.sum(u_cand * Qu_cand, dim=-1)
        h_cand_masked = torch.where(feasible, h_cand, torch.full_like(h_cand, -float("inf")))

        best_idx = torch.argmax(h_cand_masked, dim=1)
        batch_indices = torch.arange(x_mat.shape[0], device=self.device)
        u_opt = u_cand[batch_indices, best_idx, :]

        y_opt = self.cone_multiplier * torch.matmul(u_opt, self.D_0.t())

        x_norm_sq = torch.sum(x_mat ** 2, dim=1, keepdim=True)
        d_C = torch.sum((x_mat - y_opt) ** 2, dim=1, keepdim=True)
        h_C = x_norm_sq - d_C
        return d_C, h_C

    def compute_H_star(self, xi, P, Lambda):
        """Compute the constrained Hamiltonian infimum H_star(xi, P, Lambda)."""
        xi_col = xi.reshape(-1, self.state_dim)
        P_col = P.reshape(-1, 1)
        Lambda_mat = Lambda.reshape(-1, self.dim)
        if torch.any(P_col <= 0.0):
            raise ValueError("First component P must satisfy P > 0 when evaluating H_star")

        eta_t = self.compute_eta(xi_col)
        x_vec = P_col * eta_t + Lambda_mat
        _, h_C_val = self.compute_d_C_and_h_C(x_vec)
        return -h_C_val / P_col

    def f_tf(self, t, xi, P, Lambda):
        """Evaluate ESRE generator f(t, xi, P, Lambda)."""
        xi_col = xi.reshape(-1, self.state_dim)
        P_col = P.reshape(-1, 1)
        Lambda_mat = Lambda.reshape(-1, self.dim)

        alpha_t, beta_t = self.compute_alpha_and_beta(xi_col)
        inner_beta_Lambda = torch.sum(beta_t * Lambda_mat, dim=1, keepdim=True)
        H_star_val = self.compute_H_star(xi_col, P_col, Lambda_mat)

        return alpha_t * P_col + inner_beta_Lambda + H_star_val

    def g_tf(self, t, xi_T):
        """Evaluate terminal condition P(T) = G."""
        batch_size = xi_T.shape[0]
        return torch.full((batch_size, 1), self.G, dtype=self.dtype, device=self.device)


class UpperLinearBSDE1Equation(_JacobiStateCoefficientBase):
    """First-order upper-bound linear BSDE equation."""

    def __init__(self, T, a_0, a_1, c_0, c_1, kappa, theta, xi_0, sigma_xi,
                 b_0, b_1, D_0, gamma_D, num_time_interval, G=1.0, device="cpu"):
        super(UpperLinearBSDE1Equation, self).__init__(
            T=T, a_0=a_0, a_1=a_1, c_0=c_0, c_1=c_1, kappa=kappa, theta=theta,
            xi_0=xi_0, sigma_xi=sigma_xi, b_0=b_0, b_1=b_1, D_0=D_0, gamma_D=gamma_D,
            num_time_interval=num_time_interval, G=G, device=device
        )

    def f_tf(self, t, xi, P_bar_1, Lambda_bar_1):
        """Evaluate upper-bound linear BSDE generator."""
        xi_col = xi.reshape(-1, self.state_dim)
        P_bar_1_col = P_bar_1.reshape(-1, 1)
        Lambda_bar_1_mat = Lambda_bar_1.reshape(-1, self.dim)

        alpha_t, beta_t = self.compute_alpha_and_beta(xi_col)
        inner_beta_Lambda = torch.sum(beta_t * Lambda_bar_1_mat, dim=1, keepdim=True)
        return alpha_t * P_bar_1_col + inner_beta_Lambda

    def g_tf(self, t, xi_T):
        """Evaluate terminal condition P_bar_1(T) = G."""
        batch_size = xi_T.shape[0]
        return torch.full((batch_size, 1), self.G, dtype=self.dtype, device=self.device)


class LowerLinearBSDE1Equation(_JacobiStateCoefficientBase):
    """First-order lower-bound linear BSDE in reciprocal space (V, Z^V)."""

    def __init__(self, T, a_0, a_1, c_0, c_1, kappa, theta, xi_0, sigma_xi,
                 b_0, b_1, D_0, gamma_D, num_time_interval, G=1.0, device="cpu"):
        super(LowerLinearBSDE1Equation, self).__init__(
            T=T, a_0=a_0, a_1=a_1, c_0=c_0, c_1=c_1, kappa=kappa, theta=theta,
            xi_0=xi_0, sigma_xi=sigma_xi, b_0=b_0, b_1=b_1, D_0=D_0, gamma_D=gamma_D,
            num_time_interval=num_time_interval, G=G, device=device
        )

    def compute_alpha_0_and_beta_0(self, xi):
        """Compute shifted coefficients alpha_0(xi) and beta_0(xi)."""
        xi_col = xi.reshape(-1, self.state_dim)
        alpha_t, beta_t = self.compute_alpha_and_beta(xi_col)
        eta_t = self.compute_eta(xi_col)
        eta_norm_sq = torch.sum(eta_t ** 2, dim=1, keepdim=True)

        alpha_0 = alpha_t - eta_norm_sq
        beta_0 = beta_t - 2.0 * eta_t
        return alpha_0, beta_0

    def compute_tilde_alpha_and_tilde_beta(self, xi):
        """Compute linear BSDE coefficients tilde_alpha(xi) and tilde_beta(xi)."""
        alpha_0, beta_0 = self.compute_alpha_0_and_beta_0(xi)
        return -alpha_0, beta_0

    def f_tf(self, t, xi, V_val, Z_V):
        """Evaluate reciprocal linear BSDE generator for (V, Z^V)."""
        xi_col = xi.reshape(-1, self.state_dim)
        V_col = V_val.reshape(-1, 1)
        Z_V_mat = Z_V.reshape(-1, self.dim)

        tilde_alpha, tilde_beta = self.compute_tilde_alpha_and_tilde_beta(xi_col)
        inner_tilde_beta_Z = torch.sum(tilde_beta * Z_V_mat, dim=1, keepdim=True)
        return tilde_alpha * V_col + inner_tilde_beta_Z

    def g_tf(self, t, xi_T):
        """Evaluate terminal condition V(T) = 1 / G."""
        batch_size = xi_T.shape[0]
        return torch.full((batch_size, 1), 1.0 / self.G, dtype=self.dtype, device=self.device)

    @staticmethod
    def recover_lower_bound_pair(V_val, Z_V):
        """Recover original-scale lower-bound pair (P_under_1, Lambda_under_1) from (V, Z^V)."""
        if torch.any(V_val <= 0.0):
            raise ValueError("Reciprocal BSDE component V must satisfy V > 0 for inversion")
        P_under_1 = 1.0 / V_val
        Lambda_under_1 = -Z_V / (V_val ** 2)
        return P_under_1, Lambda_under_1

    def f_tf_original_scale(self, t, xi, P_under_1, Lambda_under_1):
        """Evaluate original-scale quadratic generator for lower-bound residual verification."""
        xi_col = xi.reshape(-1, self.state_dim)
        P_col = P_under_1.reshape(-1, 1)
        Lambda_mat = Lambda_under_1.reshape(-1, self.dim)

        alpha_0, beta_0 = self.compute_alpha_0_and_beta_0(xi_col)
        inner_beta0_Lambda = torch.sum(beta_0 * Lambda_mat, dim=1, keepdim=True)
        Lambda_norm_sq = torch.sum(Lambda_mat ** 2, dim=1, keepdim=True)
        return alpha_0 * P_col + inner_beta0_Lambda - Lambda_norm_sq / P_col


class IterativeESREEquation(OriginalESREEquation):
    """Iterative ESRE equation for order k -> k+1 upper and lower bound updates."""

    def __init__(self, T, a_0, a_1, c_0, c_1, kappa, theta, xi_0, sigma_xi,
                 b_0, b_1, D_0, gamma_D, num_time_interval, frozen_models,
                 branch_sign="+", G=1.0, device="cpu"):
        super(IterativeESREEquation, self).__init__(
            T=T, a_0=a_0, a_1=a_1, c_0=c_0, c_1=c_1, kappa=kappa, theta=theta,
            xi_0=xi_0, sigma_xi=sigma_xi, b_0=b_0, b_1=b_1, D_0=D_0, gamma_D=gamma_D,
            num_time_interval=num_time_interval, branch_sign=branch_sign, G=G, device=device
        )

        if not isinstance(frozen_models, (list, tuple)) or len(frozen_models) == 0:
            raise ValueError("frozen_models must be a non-empty list or tuple of trained models")

        validated_models = []
        for idx, model_item in enumerate(frozen_models):
            order_num = idx + 1
            if not isinstance(model_item, nn.Module):
                raise TypeError(f"Element at order {order_num} in frozen_models must be a torch.nn.Module")
            if not hasattr(model_item, "evaluate_original_scale_trajectory"):
                raise AttributeError(
                    f"Frozen model at order {order_num} is missing evaluate_original_scale_trajectory"
                )
            if not hasattr(model_item, "get_initial_pair_original_scale"):
                raise AttributeError(
                    f"Frozen model at order {order_num} is missing get_initial_pair_original_scale"
                )
            if int(model_item.num_time_interval) != self.num_time_interval:
                raise ValueError(
                    f"Frozen model at order {order_num} has num_time_interval ({model_item.num_time_interval}) "
                    f"mismatching equation ({self.num_time_interval})"
                )
            if int(model_item.dim) != self.dim:
                raise ValueError(
                    f"Frozen model at order {order_num} has dim ({model_item.dim}) "
                    f"mismatching equation ({self.dim})"
                )
            if int(model_item.state_dim) != self.state_dim:
                raise ValueError(
                    f"Frozen model at order {order_num} has state_dim ({model_item.state_dim}) "
                    f"mismatching equation ({self.state_dim})"
                )

            model_item = model_item.to(device=self.device, dtype=self.dtype)
            model_item.eval()
            for param in model_item.parameters():
                param.requires_grad_(False)
            validated_models.append(model_item)

        # Store frozen models in a plain Python list to isolate from parameters()
        self.frozen_models = validated_models
        self.iteration_k = len(self.frozen_models)
        self.target_order = self.iteration_k + 1

    def get_last_frozen_initial_pair_original_scale(self):
        """Return the t=0 original-scale initial pair (P_k(0), Lambda_k(0)) of the k-th frozen model."""
        return self.frozen_models[-1].get_initial_pair_original_scale()

    def compute_H_star_frozen(self, xi, P_k, P_next, Lambda_next):
        """Compute Hamiltonian infimum with frozen quadratic weight P_k."""
        xi_col = xi.reshape(-1, self.state_dim)
        Pk_col = P_k.reshape(-1, 1)
        P_next_col = P_next.reshape(-1, 1)
        Lambda_next_mat = Lambda_next.reshape(-1, self.dim)

        if torch.any(Pk_col <= 0.0):
            raise ValueError(
                f"Frozen component P_{self.iteration_k} must remain strictly positive for order {self.target_order}"
            )

        eta_t = self.compute_eta(xi_col)
        x_vec = P_next_col * eta_t + Lambda_next_mat
        _, h_C_val = self.compute_d_C_and_h_C(x_vec)
        return -h_C_val / Pk_col

    def f_tf(self, t, xi, P_k, P_next, Lambda_next):
        """Evaluate order-(k+1) iterative BSDE generator."""
        xi_col = xi.reshape(-1, self.state_dim)
        Pk_col = P_k.reshape(-1, 1)
        P_next_col = P_next.reshape(-1, 1)
        Lambda_next_mat = Lambda_next.reshape(-1, self.dim)

        alpha_t, beta_t = self.compute_alpha_and_beta(xi_col)
        inner_beta_Lambda = torch.sum(beta_t * Lambda_next_mat, dim=1, keepdim=True)
        H_star_frozen_val = self.compute_H_star_frozen(xi_col, Pk_col, P_next_col, Lambda_next_mat)

        return alpha_t * P_next_col + inner_beta_Lambda + H_star_frozen_val

    def sample(self, num_sample):
        """Sample (dW, xi_trajectory) and cascade frozen models to generate Pk_trajectory."""
        num_sample = int(num_sample)
        dW, xi_trajectory = super(IterativeESREEquation, self).sample(num_sample)

        expected_p_shape = (num_sample, 1, self.num_time_interval + 1)
        with torch.no_grad():
            Pk_trajectory = None
            for idx, frozen_model in enumerate(self.frozen_models):
                order_num = idx + 1
                frozen_model.eval()
                if idx == 0:
                    Pk_trajectory, _ = frozen_model.evaluate_original_scale_trajectory((dW, xi_trajectory))
                else:
                    Pk_trajectory, _ = frozen_model.evaluate_original_scale_trajectory(
                        (dW, xi_trajectory, Pk_trajectory)
                    )

                if tuple(Pk_trajectory.shape) != expected_p_shape:
                    raise RuntimeError(
                        f"Frozen model at order {order_num} returned trajectory shape {tuple(Pk_trajectory.shape)}, "
                        f"expected {expected_p_shape}"
                    )
                if torch.any(Pk_trajectory <= 0.0):
                    raise ValueError(
                        f"Frozen model at order {order_num} produced non-positive trajectory P_{order_num}(t)"
                    )

        return dW, xi_trajectory, Pk_trajectory

