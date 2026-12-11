import time
import numpy as np
import torch


class LinearBSDEMCInitializer:
    """Monte Carlo initial-pair estimator for homogeneous linear BSDEs via Feynman-Kac adjoint duality."""

    def __init__(self, bsde, num_mc_paths=50000, seed=None):
        self.bsde = bsde
        self.num_mc_paths = int(num_mc_paths)
        if self.num_mc_paths <= 0:
            raise ValueError(f"num_mc_paths must be a positive integer, got {self.num_mc_paths}")
        self.seed = seed
        self.device = bsde.device
        self.dtype = bsde.dtype

    def _extract_linear_coefficients(self, t_val, V_t):
        """Extract linear generator coefficients (c_t, q_t) from f_tf(t, V, Y, Z) = c * Y + <q, Z>."""
        batch_size = V_t.shape[0]
        dim = int(self.bsde.dim)

        if hasattr(self.bsde, "compute_alpha_0_and_beta_0"):
            alpha_0, beta_0 = self.bsde.compute_alpha_0_and_beta_0(V_t)
            return -alpha_0, beta_0

        ones_y = torch.ones((batch_size, 1), dtype=self.dtype, device=self.device)
        zeros_y = torch.zeros((batch_size, 1), dtype=self.dtype, device=self.device)
        zeros_z = torch.zeros((batch_size, dim), dtype=self.dtype, device=self.device)

        c_t = self.bsde.f_tf(t_val, V_t, ones_y, zeros_z)

        q_list = []
        for j in range(dim):
            e_j = torch.zeros((batch_size, dim), dtype=self.dtype, device=self.device)
            e_j[:, j] = 1.0
            q_j = self.bsde.f_tf(t_val, V_t, zeros_y, e_j)
            q_list.append(q_j)
        q_t = torch.cat(q_list, dim=1)
        return c_t, q_t

    def estimate_initial_pair(self, verbose=True):
        """Run independent Monte Carlo simulation to estimate (y_init_val, z_init_val) at t = 0."""
        start_time = time.time()

        with torch.no_grad():
            if self.seed is not None:
                cpu_rng_state = torch.get_rng_state()
                cuda_rng_state = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
                torch.manual_seed(int(self.seed))
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(int(self.seed))

            dW, V = self.bsde.sample(self.num_mc_paths)

            if self.seed is not None:
                torch.set_rng_state(cpu_rng_state)
                if cuda_rng_state is not None:
                    torch.cuda.set_rng_state_all(cuda_rng_state)

            num_steps = int(self.bsde.num_time_interval)
            dt = float(self.bsde.delta_t)

            log_gamma = torch.zeros((self.num_mc_paths, 1), dtype=self.dtype, device=self.device)
            q_0 = None

            for k in range(num_steps):
                t_k = k * dt
                V_k = V[:, :, k]
                dW_k = dW[:, :, k]

                c_k, q_k = self._extract_linear_coefficients(t_k, V_k)
                if k == 0:
                    q_0 = q_k[0:1, :]

                q_norm_sq = torch.sum(q_k ** 2, dim=1, keepdim=True)
                q_dot_dW = torch.sum(q_k * dW_k, dim=1, keepdim=True)

                log_gamma = log_gamma + (c_k - 0.5 * q_norm_sq) * dt + q_dot_dW

            gamma_T = torch.exp(log_gamma)
            g_T = self.bsde.g_tf(self.bsde.total_time, V[:, :, -1])
            xi_paths = gamma_T * g_T

            y_est_tensor = torch.mean(xi_paths, dim=0)
            y_std_error = (torch.std(xi_paths, dim=0) / np.sqrt(self.num_mc_paths)).item()

            # Orthogonal projection onto dW_0 to recover z_init(0)
            dW_0 = dW[:, :, 0]
            centered_xi = xi_paths - y_est_tensor
            martingale_proj_0 = torch.mean(centered_xi * dW_0, dim=0, keepdim=True) / dt
            z_est_tensor = martingale_proj_0 - y_est_tensor * q_0

            y_init_val = float(y_est_tensor.item())
            z_init_val = z_est_tensor.cpu().numpy()

            if hasattr(self.bsde, "recover_lower_bound_pair"):
                p0_est, lambda0_est = self.bsde.recover_lower_bound_pair(y_est_tensor, z_est_tensor)
                p0_orig = float(p0_est.item())
                lambda0_norm = float(torch.norm(lambda0_est).item())
            else:
                p0_orig = y_init_val
                lambda0_norm = float(torch.norm(z_est_tensor).item())

        elapsed = time.time() - start_time

        if verbose:
            eqn_name = self.bsde.__class__.__name__
            print("=" * 95)
            print(f"[MC Initializer] Completed Pre-Training Initial Point Estimation | Equation: {eqn_name}")
            print("-" * 95)
            print(f" • Monte Carlo Paths / Time Grid        : {self.num_mc_paths} paths | N = {num_steps}, dt = {dt:.6f}")
            print(f" • Estimated y_init(0) (± MC StdErr)    : {y_init_val:+11.6f} (± {y_std_error:.6e})")
            print(f" • Estimated Physical Value P(0)        : {p0_orig:11.6f}")
            print(f" • Estimated ||z_init(0)||_2 / ||Lambda(0)|| : {float(np.linalg.norm(z_init_val)):11.6f} / {lambda0_norm:.6f}")
            print(f" • Estimation Elapsed Time              : {elapsed:.4f} s")
            print("=" * 95 + "\n")

        return y_init_val, z_init_val