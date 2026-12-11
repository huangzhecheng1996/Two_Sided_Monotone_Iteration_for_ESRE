import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FeedForwardSubNet(nn.Module):
    """Single-step feedforward subnetwork with BatchNorm1d and ReLU layers."""

    def __init__(self, input_dim, output_dim, num_hiddens=None, device="cpu"):
        super(FeedForwardSubNet, self).__init__()
        if num_hiddens is None:
            num_hiddens = [64, 64]

        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        if self.input_dim <= 0 or self.output_dim <= 0:
            raise ValueError(
                f"Subnetwork input_dim ({self.input_dim}) and output_dim ({self.output_dim}) must be positive integers"
            )

        self.num_hiddens = [int(h) for h in num_hiddens]
        self.device = torch.device(device)
        self.dtype = torch.float64

        bn_dims = [self.input_dim] + self.num_hiddens + [self.output_dim]
        self.bn_layers = nn.ModuleList([
            nn.BatchNorm1d(
                num_features=d,
                eps=1e-6,
                momentum=0.01,
                affine=True,
                track_running_stats=True,
                device=self.device,
                dtype=self.dtype
            )
            for d in bn_dims
        ])

        dense_layers = []
        in_dim = self.input_dim
        for h_dim in self.num_hiddens:
            dense_layers.append(
                nn.Linear(in_dim, h_dim, bias=False, device=self.device, dtype=self.dtype)
            )
            in_dim = h_dim

        dense_layers.append(
            nn.Linear(in_dim, self.output_dim, bias=True, device=self.device, dtype=self.dtype)
        )
        self.dense_layers = nn.ModuleList(dense_layers)

        self._initialize_parameters()

    def _initialize_parameters(self):
        """Initialize BatchNorm1d and Linear layer parameters."""
        for bn in self.bn_layers:
            nn.init.normal_(bn.bias, mean=0.0, std=0.1)
            nn.init.uniform_(bn.weight, a=0.1, b=0.5)

        for layer in self.dense_layers:
            nn.init.xavier_uniform_(layer.weight)
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)

    def forward(self, V_t):
        """Map state V_t of shape [batch_size, input_dim] to unscaled output [batch_size, output_dim]."""
        h = V_t.reshape(-1, self.input_dim)
        h = self.bn_layers[0](h)
        for i in range(len(self.dense_layers) - 1):
            h = self.dense_layers[i](h)
            h = self.bn_layers[i + 1](h)
            h = F.relu(h)
        h = self.dense_layers[-1](h)
        h = self.bn_layers[-1](h)
        return h


class NonsharedModel(nn.Module):
    """Time-unrolled non-shared DeepBSDE network for OriginalESREEquation and first-order linear BSDEs."""

    def __init__(self, bsde, num_hiddens=None, y_init_val=None, z_init_val=None):
        super(NonsharedModel, self).__init__()
        self.bsde = bsde
        self.device = bsde.device
        self.dtype = bsde.dtype
        self.state_dim = int(bsde.state_dim)
        self.dim = int(bsde.dim)
        self.num_time_interval = int(bsde.num_time_interval)
        self.delta_t = float(bsde.delta_t)

        if num_hiddens is None:
            num_hiddens = [64, 64]
        self.num_hiddens = list(num_hiddens)

        # Trainable deterministic initial parameters at t = 0
        if y_init_val is None:
            default_y0 = 1.0 / self.bsde.G if hasattr(self.bsde, "recover_lower_bound_pair") else self.bsde.G
            y_init_tensor = torch.tensor([float(default_y0)], dtype=self.dtype, device=self.device)
        else:
            y_init_tensor = torch.as_tensor(y_init_val, dtype=self.dtype, device=self.device).reshape(1).clone()
        self.y_init = nn.Parameter(y_init_tensor)

        if z_init_val is None:
            z_init_tensor = torch.zeros((1, self.dim), dtype=self.dtype, device=self.device)
        else:
            z_init_tensor = torch.as_tensor(z_init_val, dtype=self.dtype, device=self.device).reshape(1, self.dim).clone()
        self.z_init = nn.Parameter(z_init_tensor)

        # N - 1 non-shared subnetworks for interior grid points t_1, ..., t_{N-1}
        self.subnet = nn.ModuleList([
            FeedForwardSubNet(
                input_dim=self.state_dim,
                output_dim=self.dim,
                num_hiddens=self.num_hiddens,
                device=self.device
            )
            for _ in range(self.num_time_interval - 1)
        ])

        self.time_stamp = np.arange(0, self.num_time_interval, dtype=np.float64) * self.delta_t

    def forward(self, inputs, return_full_path=False):
        """Run forward Euler recursion across the discrete time grid."""
        dW, V = inputs
        batch_size = dW.shape[0]

        all_one_vec = torch.ones((batch_size, 1), dtype=self.dtype, device=self.device)
        y = all_one_vec * self.y_init
        z = torch.matmul(all_one_vec, self.z_init)

        if return_full_path:
            y_history = [y]
            z_history = []

        for t in range(0, self.num_time_interval - 1):
            V_t = V[:, :, t]
            dW_t = dW[:, :, t]

            if return_full_path:
                z_history.append(z)

            f_val = self.bsde.f_tf(self.time_stamp[t], V_t, y, z)
            stochastic_term = torch.sum(z * dW_t, dim=1, keepdim=True)
            y = y - self.delta_t * f_val + stochastic_term

            if return_full_path:
                y_history.append(y)

            V_next = V[:, :, t + 1]
            z = self.subnet[t](V_next) / self.dim

        if return_full_path:
            z_history.append(z)

        f_last = self.bsde.f_tf(self.time_stamp[-1], V[:, :, -2], y, z)
        stochastic_last = torch.sum(z * dW[:, :, -1], dim=1, keepdim=True)
        y = y - self.delta_t * f_last + stochastic_last

        if return_full_path:
            y_history.append(y)
            y_path = torch.stack(y_history, dim=-1)
            z_path = torch.stack(z_history, dim=-1)
            return y_path, z_path

        return y

    def evaluate_original_scale_trajectory(self, inputs):
        """Return full-path trajectories (P_path, Lambda_path) in original physical scale."""
        y_path, z_path = self.forward(inputs, return_full_path=True)
        if hasattr(self.bsde, "recover_lower_bound_pair"):
            P_under_1_path, Lambda_under_1_path = self.bsde.recover_lower_bound_pair(
                y_path[:, :, :-1], z_path
            )
            P_under_1_T = 1.0 / y_path[:, :, -1:]
            P_full_path = torch.cat([P_under_1_path, P_under_1_T], dim=-1)
            return P_full_path, Lambda_under_1_path
        return y_path, z_path

    def get_initial_pair_original_scale(self):
        """Return deterministic initial pair (P(0), Lambda(0)) in original physical scale."""
        with torch.no_grad():
            y0 = self.y_init.detach()
            z0 = self.z_init.detach()
            if hasattr(self.bsde, "recover_lower_bound_pair"):
                p0, lambda0 = self.bsde.recover_lower_bound_pair(y0, z0)
            else:
                p0, lambda0 = y0, z0
            return p0.item(), lambda0.squeeze(0).cpu().numpy()


class IterativeNonsharedModel(nn.Module):
    """Time-unrolled non-shared DeepBSDE network for IterativeESREEquation with augmented state [xi, P_k]."""

    def __init__(self, bsde, num_hiddens=None, y_init_val=None, z_init_val=None):
        super(IterativeNonsharedModel, self).__init__()
        if not hasattr(bsde, "get_last_frozen_initial_pair_original_scale"):
            raise TypeError(
                "IterativeNonsharedModel requires bsde to implement get_last_frozen_initial_pair_original_scale"
            )

        self.bsde = bsde
        self.device = bsde.device
        self.dtype = bsde.dtype
        self.state_dim = int(bsde.state_dim)
        self.subnet_input_dim = self.state_dim + 1
        self.dim = int(bsde.dim)
        self.num_time_interval = int(bsde.num_time_interval)
        self.delta_t = float(bsde.delta_t)

        if num_hiddens is None:
            num_hiddens = [64, 64]
        self.num_hiddens = [int(h) for h in num_hiddens]

        # Warm-start t = 0 parameters from the k-th frozen model by default
        prev_p0, prev_lambda0 = self.bsde.get_last_frozen_initial_pair_original_scale()

        if y_init_val is None:
            y_init_tensor = torch.tensor([float(prev_p0)], dtype=self.dtype, device=self.device)
        else:
            y_init_tensor = torch.as_tensor(y_init_val, dtype=self.dtype, device=self.device).reshape(1).clone()
        if torch.any(y_init_tensor <= 0.0):
            raise ValueError(f"Initial parameter y_init must be strictly positive, got {y_init_tensor.item()}")
        self.y_init = nn.Parameter(y_init_tensor)

        if z_init_val is None:
            z_init_tensor = torch.as_tensor(prev_lambda0, dtype=self.dtype, device=self.device).reshape(1, self.dim).clone()
        else:
            z_init_tensor = torch.as_tensor(z_init_val, dtype=self.dtype, device=self.device).reshape(1, self.dim).clone()
        self.z_init = nn.Parameter(z_init_tensor)

        self.subnet = nn.ModuleList([
            FeedForwardSubNet(
                input_dim=self.subnet_input_dim,
                output_dim=self.dim,
                num_hiddens=self.num_hiddens,
                device=self.device
            )
            for _ in range(self.num_time_interval - 1)
        ])

        self.time_stamp = np.arange(0, self.num_time_interval, dtype=np.float64) * self.delta_t

    def forward(self, inputs, return_full_path=False):
        """Run forward Euler recursion using triplet inputs (dW, xi, Pk)."""
        if not isinstance(inputs, (tuple, list)) or len(inputs) != 3:
            raise ValueError("IterativeNonsharedModel.forward requires a 3-tuple (dW, xi_trajectory, Pk_trajectory)")

        dW, xi, Pk = inputs
        batch_size = dW.shape[0]

        all_one_vec = torch.ones((batch_size, 1), dtype=self.dtype, device=self.device)
        y = all_one_vec * self.y_init
        z = torch.matmul(all_one_vec, self.z_init)

        if return_full_path:
            y_history = [y]
            z_history = []

        for t in range(0, self.num_time_interval - 1):
            xi_t = xi[:, :, t]
            Pk_t = Pk[:, :, t]
            dW_t = dW[:, :, t]

            if return_full_path:
                z_history.append(z)

            f_val = self.bsde.f_tf(self.time_stamp[t], xi_t, Pk_t, y, z)
            stochastic_term = torch.sum(z * dW_t, dim=1, keepdim=True)
            y = y - self.delta_t * f_val + stochastic_term

            if return_full_path:
                y_history.append(y)

            xi_next = xi[:, :, t + 1].reshape(batch_size, self.state_dim)
            Pk_next = Pk[:, :, t + 1].reshape(batch_size, 1)
            aug_state_next = torch.cat([xi_next, Pk_next], dim=1)
            z = self.subnet[t](aug_state_next) / self.dim

        if return_full_path:
            z_history.append(z)

        f_last = self.bsde.f_tf(self.time_stamp[-1], xi[:, :, -2], Pk[:, :, -2], y, z)
        stochastic_last = torch.sum(z * dW[:, :, -1], dim=1, keepdim=True)
        y = y - self.delta_t * f_last + stochastic_last

        if return_full_path:
            y_history.append(y)
            y_path = torch.stack(y_history, dim=-1)
            z_path = torch.stack(z_history, dim=-1)
            return y_path, z_path

        return y

    def evaluate_original_scale_trajectory(self, inputs):
        """Return full-path trajectories (P_{k+1}_path, Lambda_{k+1}_path) in original scale."""
        return self.forward(inputs, return_full_path=True)

    def get_initial_pair_original_scale(self):
        """Return deterministic initial pair (P_{k+1}(0), Lambda_{k+1}(0)) in original scale."""
        with torch.no_grad():
            p0 = self.y_init.detach().item()
            lambda0 = self.z_init.detach().squeeze(0).cpu().numpy()
            return p0, lambda0

