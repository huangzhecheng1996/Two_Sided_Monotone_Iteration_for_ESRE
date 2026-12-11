import os
import time
import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim


class BSDESolver(nn.Module):
    """DeepBSDE learner with Huber terminal loss and ReduceLROnPlateau scheduling."""

    def __init__(self, bsde, model, lr=1e-2, batch_size=64, valid_size=256,
                 num_iterations=4000, logging_frequency=100, patience=30,
                 delta_clip=50.0):
        super(BSDESolver, self).__init__()
        self.bsde = bsde
        self.model = model.to(device=bsde.device, dtype=bsde.dtype)
        self.device = bsde.device
        self.dtype = bsde.dtype

        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.valid_size = int(valid_size)
        self.num_iterations = int(num_iterations)
        self.logging_frequency = int(logging_frequency)
        self.patience = int(patience)
        self.delta_clip = float(delta_clip)

        self.current_step = 0
        self.optimizer_state = None
        self.scheduler_state = None
        self.history = {
            "step": [],
            "valid_loss": [],
            "train_loss": [],
            "valid_mse": [],
            "yt_mean": [],
            "yt_std": [],
            "grad_norm_subnet": [],
            "grad_norm_init": [],
            "learning_rate": [],
            "y_init": [],
            "p0_original": [],
            "elapsed_time": []
        }

        p0_orig, _ = self.model.get_initial_pair_original_scale()
        eqn_name = self.bsde.__class__.__name__

        print("=" * 95)
        print(f"[System] Initialized DeepBSDE Solver | Equation: {eqn_name}")
        print("-" * 95)
        print(f" • Time Grid (T, N, delta_t)            : T = {self.bsde.T:.4f}, N = {self.bsde.num_time_interval}, dt = {self.bsde.delta_t:.6f}")
        print(f" • Initial Parameter y_init(0)          : {self.model.y_init.item():+11.6f}")
        print(f" • Initial Physical Value P(0)          : {p0_orig:11.6f}")
        print(f" • ReduceLROnPlateau Schedule           : lr={self.lr:.2e}, factor=0.5, patience={self.patience}")
        print(f" • Batch Size / Valid Size / Delta Clip : {self.batch_size} / {self.valid_size} / {self.delta_clip:.1f}")
        print("=" * 95 + "\n")

    def loss_fn(self, inputs, training=True):
        """Compute clipped Huber terminal loss, MSE, and terminal prediction."""
        if training:
            self.model.train()
        else:
            self.model.eval()

        dW, V = inputs
        y_terminal = self.model(inputs, return_full_path=False)
        g_terminal = self.bsde.g_tf(self.bsde.total_time, V[:, :, -1])
        delta = y_terminal - g_terminal

        abs_delta = torch.abs(delta)
        loss_tensor = torch.where(
            abs_delta < self.delta_clip,
            delta ** 2,
            2.0 * self.delta_clip * abs_delta - (self.delta_clip ** 2)
        )
        loss = torch.mean(loss_tensor)
        mse = torch.mean(delta ** 2)
        return loss, mse, y_terminal

    def train_step(self, train_data, optimizer):
        """Execute a single Adam step and record subnetwork and initial-parameter gradient norms."""
        optimizer.zero_grad()

        loss, mse, _ = self.loss_fn(train_data, training=True)
        loss.backward()

        subnet_sq_sum = 0.0
        for p in self.model.subnet.parameters():
            if p.grad is not None:
                subnet_sq_sum += p.grad.detach().norm(2).item() ** 2
        grad_norm_subnet = subnet_sq_sum ** 0.5

        init_sq_sum = 0.0
        for p in [self.model.y_init, self.model.z_init]:
            if p.grad is not None:
                init_sq_sum += p.grad.detach().norm(2).item() ** 2
        grad_norm_init = init_sq_sum ** 0.5

        optimizer.step()
        return loss.item(), mse.item(), grad_norm_subnet, grad_norm_init

    def train(self, num_iterations=None, logging_frequency=None, lr=None,
              patience=None, reset_optim_state=True, csv_path=None):
        """Run the main DeepBSDE training loop with fixed validation set and adaptive LR decay."""
        if num_iterations is not None:
            self.num_iterations = int(num_iterations)
        if logging_frequency is not None:
            self.logging_frequency = int(logging_frequency)
        if lr is not None:
            self.lr = float(lr)
        if patience is not None:
            self.patience = int(patience)

        optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.lr,
            eps=1e-8
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=self.patience
        )

        start_step = self.current_step

        if reset_optim_state:
            print(f"[Pipeline] Optimizer state reset: cleared historical momentum.")
        else:
            if self.optimizer_state is not None:
                saved_state = copy.deepcopy(self.optimizer_state)
                optimizer.load_state_dict(saved_state)
                for param_group in optimizer.param_groups:
                    param_group["lr"] = self.lr
                if self.scheduler_state is not None:
                    scheduler.load_state_dict(self.scheduler_state)
                    scheduler.num_bad_epochs = 0
                print(f"[Pipeline] Checkpoint resumed: restored and aligned optimizer momentum state.")

        scheduler.best = float("inf")
        scheduler.num_bad_epochs = 0
        scheduler.cooldown_counter = 0

        start_time = time.time()
        training_history = []

        with torch.no_grad():
            valid_data = self.bsde.sample(self.valid_size)

        target_step = start_step + self.num_iterations
        eqn_name = self.bsde.__class__.__name__

        print("\n" + "=" * 138)
        print(f" Starting DeepBSDE Training | Equation: {eqn_name} | Target Step: {target_step} | Valid Size: {self.valid_size} | Batch Size: {self.batch_size}")
        print("-" * 138)
        print(
            f"{'Step':<7} | {'Valid_Loss':<11} | {'Train_Loss':<11} | {'Valid_MSE':<11} | "
            f"{'Y_T Mean':<10} | {'Y_T Std':<10} | {'Grad_Net':<10} | {'Grad_Init':<10} | "
            f"{'LR':<9} | {'y_init(0)':<11} | {'P(0)':<11} | {'Time(s)':<7}"
        )
        print("-" * 138)

        last_train_loss = float("nan")
        last_grad_subnet = 0.0
        last_grad_init = 0.0

        try:
            loss_buffer = []
            for step in range(start_step, target_step + 1):
                if os.path.exists("stop.txt"):
                    print(f"\n[External Control] Detected stop.txt signal, executing safe exit...")
                    os.remove("stop.txt")
                    break

                current_lr = optimizer.param_groups[0]["lr"]

                if step % self.logging_frequency == 0 or step == target_step:
                    with torch.no_grad():
                        valid_loss_t, valid_mse_t, y_term_valid = self.loss_fn(valid_data, training=False)
                        valid_loss = valid_loss_t.item()
                        valid_mse = valid_mse_t.item()
                        yt_mean = y_term_valid.mean().item()
                        yt_std = y_term_valid.std().item()

                    y_init_val = self.model.y_init.item()
                    p0_orig, _ = self.model.get_initial_pair_original_scale()
                    elapsed_time = time.time() - start_time

                    training_history.append([step, valid_loss, y_init_val, p0_orig, elapsed_time])

                    self.history["step"].append(step)
                    self.history["valid_loss"].append(valid_loss)
                    self.history["train_loss"].append(last_train_loss)
                    self.history["valid_mse"].append(valid_mse)
                    self.history["yt_mean"].append(yt_mean)
                    self.history["yt_std"].append(yt_std)
                    self.history["grad_norm_subnet"].append(last_grad_subnet)
                    self.history["grad_norm_init"].append(last_grad_init)
                    self.history["learning_rate"].append(current_lr)
                    self.history["y_init"].append(y_init_val)
                    self.history["p0_original"].append(p0_orig)
                    self.history["elapsed_time"].append(elapsed_time)

                    train_loss_str = f"{last_train_loss:<11.4e}" if not np.isnan(last_train_loss) else f"{'---':<11}"
                    print(
                        f"{step:<7d} | {valid_loss:<11.4e} | {train_loss_str} | {valid_mse:<11.4e} | "
                        f"{yt_mean:<+10.5f} | {yt_std:<10.5f} | {last_grad_subnet:<10.2e} | {last_grad_init:<10.2e} | "
                        f"{current_lr:<9.2e} | {y_init_val:<+11.6f} | {p0_orig:<11.6f} | {elapsed_time:<7.1f}"
                    )

                if step < target_step:
                    train_data = self.bsde.sample(self.batch_size)
                    last_train_loss, last_mse, last_grad_subnet, last_grad_init = self.train_step(train_data, optimizer)

                    loss_buffer.append(last_mse)
                    if len(loss_buffer) > 10:
                        loss_buffer.pop(0)

                    if (step - start_step) == 10:
                        scheduler.best = float("inf")
                        scheduler.num_bad_epochs = 0
                        scheduler.cooldown_counter = 0

                    if len(loss_buffer) >= 10:
                        smoothed_loss = sum(loss_buffer) / len(loss_buffer)
                    if (step - start_step) >= 10:
                        old_lrs = [g["lr"] for g in optimizer.param_groups]
                        scheduler.step(smoothed_loss)
                        new_lrs = [g["lr"] for g in optimizer.param_groups]
                        if any(n < o for n, o in zip(new_lrs, old_lrs)):
                            scheduler.best = float("inf")

                    self.current_step = step + 1

        except KeyboardInterrupt:
            print(f"\n[Manual Interrupt] Signal captured, state locked at step {self.current_step}.")

        self.optimizer_state = optimizer.state_dict()
        self.scheduler_state = scheduler.state_dict()

        print("-" * 138)
        final_p0, _ = self.model.get_initial_pair_original_scale()
        print(
            f"========== Training Completed (Step: {self.current_step} | "
            f"y_init(0): {self.model.y_init.item():+.6f} | P(0): {final_p0:.6f}) ==========\n"
        )

        if csv_path is not None:
            self.export_history_to_csv(csv_path)

        return np.array(training_history)

    def export_history_to_csv(self, csv_path="bsde_training_history.csv"):
        """Export recorded training metrics to a CSV file."""
        if not self.history["step"]:
            return
        df = pd.DataFrame(self.history)
        dir_name = os.path.dirname(os.path.abspath(csv_path))
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        df.to_csv(csv_path, index=False)
        print(f">>> [Data Export] Exported training history to: {csv_path}")

    def save_model(self, file_path="bsde_model_checkpoint.pt", csv_path="bsde_training_history.csv"):
        """Save model parameters, optimizer and scheduler states, and training history."""
        p0_orig, lambda0_orig = self.model.get_initial_pair_original_scale()
        save_dict = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state": self.optimizer_state,
            "scheduler_state": self.scheduler_state,
            "current_step": self.current_step,
            "y_init": self.model.y_init.item(),
            "P0_original": p0_orig,
            "Lambda0_original": lambda0_orig,
            "history": copy.deepcopy(self.history)
        }
        dir_name = os.path.dirname(os.path.abspath(file_path))
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        torch.save(save_dict, file_path)
        print(f">>> [Model Saved] Parameters and optimizer states saved to: {file_path}")
        if csv_path is not None:
            self.export_history_to_csv(csv_path)

    def load_model(self, file_path="bsde_model_checkpoint.pt"):
        """Load model checkpoint and restore optimizer, scheduler, and training history."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Checkpoint file not found: {file_path}")
        checkpoint = torch.load(file_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.current_step = int(checkpoint["current_step"])
        loaded_history = checkpoint["history"]
        self.history = {k: list(loaded_history[k]) for k in self.history.keys()}
        self.optimizer_state = checkpoint["optimizer_state"]
        self.scheduler_state = checkpoint["scheduler_state"]

        p0_orig, _ = self.model.get_initial_pair_original_scale()
        print(f">>> [Model Loaded] Restored checkpoint at Step {self.current_step}")
        print(f" • y_init(0) = {self.model.y_init.item():+10.6f} | P(0) = {p0_orig:10.6f}")
        return checkpoint


class IterativeBSDESolver(nn.Module):
    """Iterative DeepBSDE learner for order k -> k+1 upper and lower bound updates."""

    REQUIRED_SYSTEM_CONFIG_KEYS = (
        "T", "a_0", "a_1", "c_0", "c_1", "kappa", "theta", "xi_0",
        "sigma_xi", "b_0", "b_1", "D_0", "gamma_D", "num_time_interval", "G"
    )

    def __init__(self, bsde, model, bound_type, prev_checkpoint_paths=None,
                 lr=1e-2, batch_size=64, valid_size=256, num_iterations=4000,
                 logging_frequency=100, patience=30, delta_clip=50.0):
        super(IterativeBSDESolver, self).__init__()
        if bound_type not in ("upper", "lower"):
            raise ValueError(f"bound_type must be 'upper' or 'lower', got {bound_type}")
        if not hasattr(bsde, "frozen_models") or not hasattr(bsde, "target_order"):
            raise TypeError("IterativeBSDESolver requires bsde to be an IterativeESREEquation with frozen_models and target_order")

        self.bsde = bsde
        self.model = model.to(device=bsde.device, dtype=bsde.dtype)
        self.device = bsde.device
        self.dtype = bsde.dtype
        self.bound_type = bound_type
        self.iteration_k = int(bsde.iteration_k)
        self.target_order = int(bsde.target_order)
        self.branch_sign = bsde.branch_sign

        if prev_checkpoint_paths is None:
            self.prev_checkpoint_paths = []
        else:
            if not isinstance(prev_checkpoint_paths, (list, tuple)):
                raise TypeError("prev_checkpoint_paths must be a list or tuple of file path strings")
            if len(prev_checkpoint_paths) != self.iteration_k:
                raise ValueError(
                    f"Length of prev_checkpoint_paths ({len(prev_checkpoint_paths)}) "
                    f"must equal len(bsde.frozen_models) ({self.iteration_k})"
                )
            self.prev_checkpoint_paths = [str(p) for p in prev_checkpoint_paths]

        self.lr = float(lr)
        self.batch_size = int(batch_size)
        self.valid_size = int(valid_size)
        self.num_iterations = int(num_iterations)
        self.logging_frequency = int(logging_frequency)
        self.patience = int(patience)
        self.delta_clip = float(delta_clip)

        self.current_step = 0
        self.optimizer_state = None
        self.scheduler_state = None
        self.history = {
            "step": [],
            "valid_loss": [],
            "train_loss": [],
            "valid_mse": [],
            "yt_mean": [],
            "yt_std": [],
            "grad_norm_subnet": [],
            "grad_norm_init": [],
            "learning_rate": [],
            "y_init": [],
            "p0_original": [],
            "elapsed_time": []
        }

        prev_p0, _ = self.bsde.get_last_frozen_initial_pair_original_scale()
        p0_orig, _ = self.model.get_initial_pair_original_scale()
        eqn_name = self.bsde.__class__.__name__

        print("=" * 95)
        print(
            f"[System] Initialized Iterative DeepBSDE Solver | Equation: {eqn_name} | "
            f"Bound: {self.bound_type} (P_{self.iteration_k} -> P_{self.target_order}, branch='{self.branch_sign}')"
        )
        print("-" * 95)
        print(f" • Time Grid (T, N, delta_t)            : T = {self.bsde.T:.4f}, N = {self.bsde.num_time_interval}, dt = {self.bsde.delta_t:.6f}")
        print(f" • Loaded Frozen Models Count           : {self.iteration_k} checkpoints")
        for idx, ckpt_p in enumerate(self.prev_checkpoint_paths):
            f_p0, _ = self.bsde.frozen_models[idx].get_initial_pair_original_scale()
            print(f"   - Order {idx + 1} Checkpoint                 : {ckpt_p} (P_{idx + 1}(0) = {f_p0:.6f})")
        print(f" • Previous Frozen Value P_{self.iteration_k}(0)         : {prev_p0:11.6f}")
        print(f" • Initial Parameter y_init(0) / P_{self.target_order}(0) : {self.model.y_init.item():+11.6f} / {p0_orig:11.6f}")
        print(f" • ReduceLROnPlateau Schedule           : lr={self.lr:.2e}, factor=0.5, patience={self.patience}")
        print(f" • Batch Size / Valid Size / Delta Clip : {self.batch_size} / {self.valid_size} / {self.delta_clip:.1f}")
        print("=" * 95 + "\n")

    @classmethod
    def _validate_and_extract_system_kwargs(cls, system_config, device):
        if not isinstance(system_config, dict):
            raise TypeError("system_config must be a dict containing exogenous system coefficients")
        missing_keys = [k for k in cls.REQUIRED_SYSTEM_CONFIG_KEYS if k not in system_config]
        if missing_keys:
            raise KeyError(f"system_config is missing required exogenous keys: {missing_keys}")

        return {
            "T": system_config["T"],
            "a_0": system_config["a_0"],
            "a_1": system_config["a_1"],
            "c_0": system_config["c_0"],
            "c_1": system_config["c_1"],
            "kappa": system_config["kappa"],
            "theta": system_config["theta"],
            "xi_0": system_config["xi_0"],
            "sigma_xi": system_config["sigma_xi"],
            "b_0": system_config["b_0"],
            "b_1": system_config["b_1"],
            "D_0": system_config["D_0"],
            "gamma_D": system_config["gamma_D"],
            "num_time_interval": system_config["num_time_interval"],
            "G": system_config["G"],
            "device": device
        }

    @classmethod
    def build_frozen_model_chain(cls, prev_checkpoint_paths, bound_type, system_config,
                                 num_hiddens, branch_sign="+", device="cpu"):
        """Rebuild and freeze an ordered chain of k trained models from checkpoint files."""
        from ESREEquation import (
            UpperLinearBSDE1Equation,
            LowerLinearBSDE1Equation,
            IterativeESREEquation
        )
        from FeedForwardNet import (
            NonsharedModel,
            IterativeNonsharedModel
        )

        if bound_type not in ("upper", "lower"):
            raise ValueError(f"bound_type must be 'upper' or 'lower', got {bound_type}")
        if not isinstance(prev_checkpoint_paths, (list, tuple)) or len(prev_checkpoint_paths) == 0:
            raise ValueError("prev_checkpoint_paths must be a non-empty list or tuple of ordered .pt paths")
        if num_hiddens is None or len(num_hiddens) == 0:
            raise ValueError("num_hiddens must be a non-empty list of hidden dimensions, e.g. [64, 64]")

        target_device = torch.device(device)
        base_kwargs = cls._validate_and_extract_system_kwargs(system_config, device=target_device)

        if isinstance(num_hiddens[0], (list, tuple)):
            if len(num_hiddens) != len(prev_checkpoint_paths):
                raise ValueError(
                    f"Per-order num_hiddens length ({len(num_hiddens)}) "
                    f"must equal prev_checkpoint_paths length ({len(prev_checkpoint_paths)})"
                )
            hiddens_per_order = [[int(h) for h in h_list] for h_list in num_hiddens]
        else:
            shared_hiddens = [int(h) for h in num_hiddens]
            hiddens_per_order = [shared_hiddens for _ in range(len(prev_checkpoint_paths))]

        frozen_models = []
        for idx, ckpt_path in enumerate(prev_checkpoint_paths):
            order_num = idx + 1
            ckpt_path_str = str(ckpt_path)
            if not os.path.exists(ckpt_path_str):
                raise FileNotFoundError(f"Order-{order_num} checkpoint file not found: {ckpt_path_str}")

            ckpt_data = torch.load(ckpt_path_str, map_location=target_device, weights_only=False)
            if not isinstance(ckpt_data, dict):
                raise TypeError(f"Order-{order_num} checkpoint content must be a dict: {ckpt_path_str}")
            if "model_state_dict" not in ckpt_data:
                raise KeyError(f"Order-{order_num} checkpoint is missing 'model_state_dict': {ckpt_path_str}")

            if "bound_type" in ckpt_data and ckpt_data["bound_type"] != bound_type:
                raise ValueError(
                    f"Order-{order_num} checkpoint bound_type ('{ckpt_data['bound_type']}') "
                    f"mismatches requested bound_type ('{bound_type}')"
                )
            if "branch_sign" in ckpt_data and ckpt_data["branch_sign"] != branch_sign:
                raise ValueError(
                    f"Order-{order_num} checkpoint branch_sign ('{ckpt_data['branch_sign']}') "
                    f"mismatches requested branch_sign ('{branch_sign}')"
                )
            if "target_order" in ckpt_data and int(ckpt_data["target_order"]) != order_num:
                raise ValueError(
                    f"Order-{order_num} checkpoint target_order ({ckpt_data['target_order']}) "
                    f"mismatches list position ({order_num})"
                )

            cur_hiddens = hiddens_per_order[idx]
            if idx == 0:
                if bound_type == "upper":
                    eq_i = UpperLinearBSDE1Equation(**base_kwargs)
                else:
                    eq_i = LowerLinearBSDE1Equation(**base_kwargs)
                model_i = NonsharedModel(bsde=eq_i, num_hiddens=cur_hiddens)
            else:
                eq_i = IterativeESREEquation(
                    **base_kwargs,
                    frozen_models=list(frozen_models),
                    branch_sign=branch_sign
                )
                model_i = IterativeNonsharedModel(bsde=eq_i, num_hiddens=cur_hiddens)

            model_i.load_state_dict(ckpt_data["model_state_dict"], strict=True)
            model_i = model_i.to(device=target_device, dtype=eq_i.dtype)
            model_i.eval()
            for param in model_i.parameters():
                param.requires_grad_(False)

            frozen_models.append(model_i)

        return frozen_models

    @classmethod
    def from_checkpoints(cls, prev_checkpoint_paths, bound_type, system_config,
                         num_hiddens, branch_sign="+", device="cpu",
                         y_init_val=None, z_init_val=None, frozen_num_hiddens=None,
                         lr=1e-2, batch_size=64, valid_size=256, num_iterations=4000,
                         logging_frequency=100, patience=30, delta_clip=50.0):
        """Construct an order-(k+1) IterativeBSDESolver directly from k ordered prior checkpoints."""
        from ESREEquation import IterativeESREEquation
        from FeedForwardNet import IterativeNonsharedModel

        if num_hiddens is None or len(num_hiddens) == 0:
            raise ValueError("num_hiddens for the target model must be a non-empty list, e.g. [64, 64]")
        chain_hiddens = num_hiddens if frozen_num_hiddens is None else frozen_num_hiddens

        target_device = torch.device(device)
        frozen_models = cls.build_frozen_model_chain(
            prev_checkpoint_paths=prev_checkpoint_paths,
            bound_type=bound_type,
            system_config=system_config,
            num_hiddens=chain_hiddens,
            branch_sign=branch_sign,
            device=target_device
        )

        base_kwargs = cls._validate_and_extract_system_kwargs(system_config, device=target_device)
        bsde_next = IterativeESREEquation(
            **base_kwargs,
            frozen_models=frozen_models,
            branch_sign=branch_sign,
        )
        model_next = IterativeNonsharedModel(
            bsde=bsde_next,
            num_hiddens=[int(h) for h in num_hiddens],
            y_init_val=y_init_val,
            z_init_val=z_init_val
        )

        return cls(
            bsde=bsde_next,
            model=model_next,
            bound_type=bound_type,
            prev_checkpoint_paths=prev_checkpoint_paths,
            lr=lr,
            batch_size=batch_size,
            valid_size=valid_size,
            num_iterations=num_iterations,
            logging_frequency=logging_frequency,
            patience=patience,
            delta_clip=delta_clip
        )

    def loss_fn(self, inputs, training=True):
        """Compute clipped Huber terminal loss, MSE, and terminal prediction on triplet inputs."""
        if training:
            self.model.train()
        else:
            self.model.eval()

        if not isinstance(inputs, (tuple, list)) or len(inputs) != 3:
            raise ValueError("IterativeBSDESolver.loss_fn requires a 3-tuple (dW, xi_trajectory, Pk_trajectory)")

        dW, xi, Pk = inputs
        y_terminal = self.model(inputs, return_full_path=False)
        g_terminal = self.bsde.g_tf(self.bsde.total_time, xi[:, :, -1])
        delta = y_terminal - g_terminal

        abs_delta = torch.abs(delta)
        loss_tensor = torch.where(
            abs_delta < self.delta_clip,
            delta ** 2,
            2.0 * self.delta_clip * abs_delta - (self.delta_clip ** 2)
        )
        loss = torch.mean(loss_tensor)
        mse = torch.mean(delta ** 2)
        return loss, mse, y_terminal

    def train_step(self, train_data, optimizer):
        """Execute a single Adam step on the order-(k+1) model and record gradient norms."""
        optimizer.zero_grad()

        loss, mse, _ = self.loss_fn(train_data, training=True)
        loss.backward()

        subnet_sq_sum = 0.0
        for p in self.model.subnet.parameters():
            if p.grad is not None:
                subnet_sq_sum += p.grad.detach().norm(2).item() ** 2
        grad_norm_subnet = subnet_sq_sum ** 0.5

        init_sq_sum = 0.0
        for p in [self.model.y_init, self.model.z_init]:
            if p.grad is not None:
                init_sq_sum += p.grad.detach().norm(2).item() ** 2
        grad_norm_init = init_sq_sum ** 0.5

        optimizer.step()
        return loss.item(), mse.item(), grad_norm_subnet, grad_norm_init

    def train(self, num_iterations=None, logging_frequency=None, lr=None,
              patience=None, reset_optim_state=True, csv_path=None):
        """Run the main iterative DeepBSDE training loop."""
        if num_iterations is not None:
            self.num_iterations = int(num_iterations)
        if logging_frequency is not None:
            self.logging_frequency = int(logging_frequency)
        if lr is not None:
            self.lr = float(lr)
        if patience is not None:
            self.patience = int(patience)

        optimizer = optim.Adam(
            self.model.parameters(),
            lr=self.lr,
            eps=1e-8
        )
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.5,
            patience=self.patience
        )

        start_step = self.current_step

        if reset_optim_state:
            print(f"[Pipeline] Optimizer state reset: cleared historical momentum.")
        else:
            if self.optimizer_state is not None:
                saved_state = copy.deepcopy(self.optimizer_state)
                optimizer.load_state_dict(saved_state)
                for param_group in optimizer.param_groups:
                    param_group["lr"] = self.lr
                if self.scheduler_state is not None:
                    scheduler.load_state_dict(self.scheduler_state)
                    scheduler.num_bad_epochs = 0
                print(f"[Pipeline] Checkpoint resumed: restored and aligned optimizer momentum state.")

        scheduler.best = float("inf")
        scheduler.num_bad_epochs = 0
        scheduler.cooldown_counter = 0

        start_time = time.time()
        training_history = []

        with torch.no_grad():
            valid_data = self.bsde.sample(self.valid_size)

        target_step = start_step + self.num_iterations
        eqn_name = self.bsde.__class__.__name__

        print("\n" + "=" * 138)
        print(
            f" Starting Iterative DeepBSDE Training | Equation: {eqn_name} "
            f"({self.bound_type} P_{self.target_order}, branch='{self.branch_sign}') | "
            f"Target Step: {target_step} | Valid Size: {self.valid_size} | Batch Size: {self.batch_size}"
        )
        print("-" * 138)
        print(
            f"{'Step':<7} | {'Valid_Loss':<11} | {'Train_Loss':<11} | {'Valid_MSE':<11} | "
            f"{'Y_T Mean':<10} | {'Y_T Std':<10} | {'Grad_Net':<10} | {'Grad_Init':<10} | "
            f"{'LR':<9} | {'y_init(0)':<11} | {'P(0)':<11} | {'Time(s)':<7}"
        )
        print("-" * 138)

        last_train_loss = float("nan")
        last_grad_subnet = 0.0
        last_grad_init = 0.0

        try:
            loss_buffer = []
            for step in range(start_step, target_step + 1):
                if os.path.exists("stop.txt"):
                    print(f"\n[External Control] Detected stop.txt signal, executing safe exit...")
                    os.remove("stop.txt")
                    break

                current_lr = optimizer.param_groups[0]["lr"]

                if step % self.logging_frequency == 0 or step == target_step:
                    with torch.no_grad():
                        valid_loss_t, valid_mse_t, y_term_valid = self.loss_fn(valid_data, training=False)
                        valid_loss = valid_loss_t.item()
                        valid_mse = valid_mse_t.item()
                        yt_mean = y_term_valid.mean().item()
                        yt_std = y_term_valid.std().item()

                    y_init_val = self.model.y_init.item()
                    p0_orig, _ = self.model.get_initial_pair_original_scale()
                    elapsed_time = time.time() - start_time

                    training_history.append([step, valid_loss, y_init_val, p0_orig, elapsed_time])

                    self.history["step"].append(step)
                    self.history["valid_loss"].append(valid_loss)
                    self.history["train_loss"].append(last_train_loss)
                    self.history["valid_mse"].append(valid_mse)
                    self.history["yt_mean"].append(yt_mean)
                    self.history["yt_std"].append(yt_std)
                    self.history["grad_norm_subnet"].append(last_grad_subnet)
                    self.history["grad_norm_init"].append(last_grad_init)
                    self.history["learning_rate"].append(current_lr)
                    self.history["y_init"].append(y_init_val)
                    self.history["p0_original"].append(p0_orig)
                    self.history["elapsed_time"].append(elapsed_time)

                    train_loss_str = f"{last_train_loss:<11.4e}" if not np.isnan(last_train_loss) else f"{'---':<11}"
                    print(
                        f"{step:<7d} | {valid_loss:<11.4e} | {train_loss_str} | {valid_mse:<11.4e} | "
                        f"{yt_mean:<+10.5f} | {yt_std:<10.5f} | {last_grad_subnet:<10.2e} | {last_grad_init:<10.2e} | "
                        f"{current_lr:<9.2e} | {y_init_val:<+11.6f} | {p0_orig:<11.6f} | {elapsed_time:<7.1f}"
                    )

                if step < target_step:
                    train_data = self.bsde.sample(self.batch_size)
                    last_train_loss, last_mse, last_grad_subnet, last_grad_init = self.train_step(train_data, optimizer)

                    loss_buffer.append(last_mse)
                    if len(loss_buffer) > 10:
                        loss_buffer.pop(0)

                    if (step - start_step) == 10:
                        scheduler.best = float("inf")
                        scheduler.num_bad_epochs = 0
                        scheduler.cooldown_counter = 0

                    if len(loss_buffer) >= 10:
                        smoothed_loss = sum(loss_buffer) / len(loss_buffer)
                    if (step - start_step) >= 10:
                        old_lrs = [g["lr"] for g in optimizer.param_groups]
                        scheduler.step(smoothed_loss)
                        new_lrs = [g["lr"] for g in optimizer.param_groups]
                        if any(n < o for n, o in zip(new_lrs, old_lrs)):
                            scheduler.best = float("inf")

                    self.current_step = step + 1

        except KeyboardInterrupt:
            print(f"\n[Manual Interrupt] Signal captured, state locked at step {self.current_step}.")

        self.optimizer_state = optimizer.state_dict()
        self.scheduler_state = scheduler.state_dict()

        print("-" * 138)
        final_p0, _ = self.model.get_initial_pair_original_scale()
        print(
            f"========== Training Completed (Order: P_{self.target_order} [{self.bound_type}] | "
            f"Step: {self.current_step} | y_init(0): {self.model.y_init.item():+.6f} | P(0): {final_p0:.6f}) ==========\n"
        )

        if csv_path is not None:
            self.export_history_to_csv(csv_path)

        return np.array(training_history)

    def export_history_to_csv(self, csv_path="iterative_bsde_training_history.csv"):
        """Export iterative training metrics to a CSV file."""
        if not self.history["step"]:
            return
        df = pd.DataFrame(self.history)
        dir_name = os.path.dirname(os.path.abspath(csv_path))
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        df.to_csv(csv_path, index=False)
        print(f">>> [Data Export] Exported training history to: {csv_path}")

    def save_model(self, file_path="iterative_bsde_checkpoint.pt", csv_path="iterative_bsde_training_history.csv"):
        """Save order-(k+1) model checkpoint, iteration metadata, and training history."""
        p0_orig, lambda0_orig = self.model.get_initial_pair_original_scale()
        prev_p0, _ = self.bsde.get_last_frozen_initial_pair_original_scale()
        save_dict = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state": self.optimizer_state,
            "scheduler_state": self.scheduler_state,
            "current_step": self.current_step,
            "bound_type": self.bound_type,
            "branch_sign": self.branch_sign,
            "iteration_k": self.iteration_k,
            "target_order": self.target_order,
            "num_hiddens": list(self.model.num_hiddens),
            "prev_checkpoint_paths": list(self.prev_checkpoint_paths),
            "prev_P0_original": prev_p0,
            "y_init": self.model.y_init.item(),
            "P0_original": p0_orig,
            "Lambda0_original": lambda0_orig,
            "history": copy.deepcopy(self.history)
        }
        dir_name = os.path.dirname(os.path.abspath(file_path))
        if dir_name:
            os.makedirs(dir_name, exist_ok=True)
        torch.save(save_dict, file_path)
        print(f">>> [Model Saved] Order P_{self.target_order} ({self.bound_type}) checkpoint saved to: {file_path}")
        if csv_path is not None:
            self.export_history_to_csv(csv_path)

    def load_model(self, file_path="iterative_bsde_checkpoint.pt"):
        """Load order-(k+1) model checkpoint and validate bound_type and target_order."""
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Checkpoint file not found: {file_path}")
        checkpoint = torch.load(file_path, map_location=self.device, weights_only=False)
        if "bound_type" in checkpoint and checkpoint["bound_type"] != self.bound_type:
            raise ValueError(
                f"Checkpoint bound_type ('{checkpoint['bound_type']}') mismatches solver ('{self.bound_type}')"
            )
        if "target_order" in checkpoint and int(checkpoint["target_order"]) != self.target_order:
            raise ValueError(
                f"Checkpoint target_order ({checkpoint['target_order']}) mismatches solver ({self.target_order})"
            )

        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.current_step = int(checkpoint["current_step"])
        loaded_history = checkpoint["history"]
        self.history = {k: list(loaded_history[k]) for k in self.history.keys()}
        self.optimizer_state = checkpoint["optimizer_state"]
        self.scheduler_state = checkpoint["scheduler_state"]

        p0_orig, _ = self.model.get_initial_pair_original_scale()
        print(f">>> [Model Loaded] Restored Order P_{self.target_order} ({self.bound_type}) checkpoint at Step {self.current_step}")
        print(f" • y_init(0) = {self.model.y_init.item():+10.6f} | P_{self.target_order}(0) = {p0_orig:10.6f}")
        return checkpoint

