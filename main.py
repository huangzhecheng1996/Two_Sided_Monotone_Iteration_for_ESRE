import numpy as np
import torch

from ESREEquation import (
    LowerLinearBSDE1Equation,
    UpperLinearBSDE1Equation,
    OriginalESREEquation
)
from FeedForwardNet import NonsharedModel
from BSDESolver import BSDESolver, IterativeBSDESolver
from LinearBSDEMCInitializer import LinearBSDEMCInitializer


if __name__ == "__main__":
    # ==========================================================================
    # 1. Global random seed, device, and common exogenous system configuration
    # ==========================================================================
    SEED = 1234
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    T = 1.0                      # Terminal time
    num_time_interval = 100      # Number of discrete time steps N (dt = 0.01)
    G = 1.0                      # Terminal weight

    # Bounded Jacobi state process parameters: xi(t) in (0, 1)
    kappa = 2.0                  # Mean-reversion speed
    theta = 0.5                  # Long-term mean
    xi_0 = 0.5                   # Initial state

    # Brownian driving vector sigma_xi in R^{10 x 1} (satisfies Feller condition)
    sigma_xi = np.array([
        [0.50], [0.40], [-0.40], [0.25], [-0.25],
        [0.50], [-0.40], [0.25], [-0.40], [0.25]
    ], dtype=np.float64)

    # State drift coefficients: A(t) = a_0 + a_1 * xi(t)
    a_0 = 0.02
    a_1 = 0.06

    # State diffusion coefficient vectors: C(t) = c_0 + c_1 * xi(t) in R^{10 x 1}
    c_0 = np.array([
        [0.02], [-0.01], [0.015], [-0.02], [0.01],
        [-0.015], [0.02], [-0.01], [0.01], [-0.015]
    ], dtype=np.float64)
    c_1 = np.array([
        [0.06], [0.04], [-0.05], [0.05], [-0.04],
        [0.06], [-0.05], [0.04], [-0.04], [0.05]
    ], dtype=np.float64)

    # Control drift vectors B(t)^T = b_0 + b_1 * xi(t) in R^{5 x 1} and modulation scalar gamma_D
    b_0 = np.array([[-0.03], [0.025], [-0.025], [0.03], [-0.02]], dtype=np.float64)
    b_1 = np.array([[-0.07], [0.05],  [-0.06],  [0.045], [-0.055]], dtype=np.float64)
    gamma_D = -0.20

    # Baseline control diffusion matrix D_0 in R^{10 x 5} (full column rank)
    D_0 = np.array([
        [0.25, 0.05, 0.00, 0.00, 0.00],
        [0.05, 0.22, 0.04, 0.00, 0.00],
        [0.00, 0.04, 0.20, 0.05, 0.00],
        [0.00, 0.00, 0.05, 0.24, 0.06],
        [0.00, 0.00, 0.00, 0.06, 0.21],
        [0.10, 0.00, 0.00, 0.00, 0.03],
        [0.02, 0.08, 0.00, 0.00, 0.00],
        [0.00, 0.02, 0.09, 0.00, 0.00],
        [0.00, 0.00, 0.03, 0.11, 0.00],
        [0.00, 0.00, 0.00, 0.02, 0.10]
    ], dtype=np.float64)

    system_config = {
        "T": T,
        "a_0": a_0,
        "a_1": a_1,
        "c_0": c_0,
        "c_1": c_1,
        "kappa": kappa,
        "theta": theta,
        "xi_0": xi_0,
        "sigma_xi": sigma_xi,
        "b_0": b_0,
        "b_1": b_1,
        "D_0": D_0,
        "gamma_D": gamma_D,
        "num_time_interval": num_time_interval,
        "G": G
    }

    branch_sign = "+"
    num_hiddens = [64, 64]

    lr = 1e-2
    patience = 300
    batch_size = 4096
    valid_size = 512
    num_iterations = 4000
    logging_frequency = 100
    delta_clip = 50.0

    # ==========================================================================
    # 2. Stage I: Lower-bound sequence training (Order 1 baseline & Order 2 step)
    # ==========================================================================
    # 2.1 Lower-bound Order 1: Linear BSDE in reciprocal space
    lower_bsde_1 = LowerLinearBSDE1Equation(
        T=T,
        a_0=a_0,
        a_1=a_1,
        c_0=c_0,
        c_1=c_1,
        kappa=kappa,
        theta=theta,
        xi_0=xi_0,
        sigma_xi=sigma_xi,
        b_0=b_0,
        b_1=b_1,
        D_0=D_0,
        gamma_D=gamma_D,
        num_time_interval=num_time_interval,
        G=G,
        device=device
    )

    lower_mc_init = LinearBSDEMCInitializer(
        bsde=lower_bsde_1,
        num_mc_paths=50000,
        seed=SEED
    )
    y_init_low_1, z_init_low_1 = lower_mc_init.estimate_initial_pair(verbose=True)

    lower_model_1 = NonsharedModel(
        bsde=lower_bsde_1,
        num_hiddens=num_hiddens,
        y_init_val=y_init_low_1,
        z_init_val=z_init_low_1
    )

    lower_solver_1 = BSDESolver(
        bsde=lower_bsde_1,
        model=lower_model_1,
        lr=lr,
        batch_size=batch_size,
        valid_size=valid_size,
        num_iterations=num_iterations,
        logging_frequency=logging_frequency,
        patience=patience,
        delta_clip=delta_clip
    )

    lower_history_1 = lower_solver_1.train(
        num_iterations=num_iterations,
        logging_frequency=logging_frequency,
        lr=lr,
        patience=patience,
        reset_optim_state=True,
        csv_path="lower_bsde1_history.csv"
    )

    lower_solver_1.save_model(
        file_path="lower_bsde1_checkpoint.pt",
        csv_path="lower_bsde1_history.csv"
    )

    # 2.2 Lower-bound Order 2: Iterative linear BSDE chained from frozen Order 1
    # (For Order m >= 3, append "lower_bsde2_checkpoint.pt", ... to prev_checkpoint_paths)
    lower_p2_solver = IterativeBSDESolver.from_checkpoints(
        prev_checkpoint_paths=["lower_bsde1_checkpoint.pt"],
        bound_type="lower",
        system_config=system_config,
        num_hiddens=num_hiddens,
        branch_sign=branch_sign,
        device=device,
        lr=lr,
        batch_size=batch_size,
        valid_size=valid_size,
        num_iterations=num_iterations,
        logging_frequency=logging_frequency,
        patience=patience,
        delta_clip=delta_clip
    )

    lower_history_2 = lower_p2_solver.train(
        num_iterations=num_iterations,
        logging_frequency=logging_frequency,
        lr=lr,
        patience=patience,
        reset_optim_state=True,
        csv_path="lower_bsde2_history.csv"
    )

    lower_p2_solver.save_model(
        file_path="lower_bsde2_checkpoint.pt",
        csv_path="lower_bsde2_history.csv"
    )

    p0_lower, _ = lower_p2_solver.model.get_initial_pair_original_scale()
    p0_lower = float(p0_lower)

    # ==========================================================================
    # 3. Stage II: Upper-bound sequence training (Order 1 baseline & Order 2 step)
    # ==========================================================================
    # 3.1 Upper-bound Order 1: Linear BSDE in original physical space
    upper_bsde_1 = UpperLinearBSDE1Equation(
        T=T,
        a_0=a_0,
        a_1=a_1,
        c_0=c_0,
        c_1=c_1,
        kappa=kappa,
        theta=theta,
        xi_0=xi_0,
        sigma_xi=sigma_xi,
        b_0=b_0,
        b_1=b_1,
        D_0=D_0,
        gamma_D=gamma_D,
        num_time_interval=num_time_interval,
        G=G,
        device=device
    )

    upper_mc_init = LinearBSDEMCInitializer(
        bsde=upper_bsde_1,
        num_mc_paths=50000,
        seed=SEED
    )
    y_init_up_1, z_init_up_1 = upper_mc_init.estimate_initial_pair(verbose=True)

    upper_model_1 = NonsharedModel(
        bsde=upper_bsde_1,
        num_hiddens=num_hiddens,
        y_init_val=y_init_up_1,
        z_init_val=z_init_up_1
    )

    upper_solver_1 = BSDESolver(
        bsde=upper_bsde_1,
        model=upper_model_1,
        lr=lr,
        batch_size=batch_size,
        valid_size=valid_size,
        num_iterations=num_iterations,
        logging_frequency=logging_frequency,
        patience=patience,
        delta_clip=delta_clip
    )

    upper_history_1 = upper_solver_1.train(
        num_iterations=num_iterations,
        logging_frequency=logging_frequency,
        lr=lr,
        patience=patience,
        reset_optim_state=True,
        csv_path="upper_bsde1_history.csv"
    )

    upper_solver_1.save_model(
        file_path="upper_bsde1_checkpoint.pt",
        csv_path="upper_bsde1_history.csv"
    )

    # 3.2 Upper-bound Order 2: Iterative linear BSDE chained from frozen Order 1
    # (For Order m >= 3, append "upper_bsde2_checkpoint.pt", ... to prev_checkpoint_paths)
    upper_p2_solver = IterativeBSDESolver.from_checkpoints(
        prev_checkpoint_paths=["upper_bsde1_checkpoint.pt"],
        bound_type="upper",
        system_config=system_config,
        num_hiddens=num_hiddens,
        branch_sign=branch_sign,
        device=device,
        lr=lr,
        batch_size=batch_size,
        valid_size=valid_size,
        num_iterations=num_iterations,
        logging_frequency=logging_frequency,
        patience=patience,
        delta_clip=delta_clip
    )

    upper_history_2 = upper_p2_solver.train(
        num_iterations=num_iterations,
        logging_frequency=logging_frequency,
        lr=lr,
        patience=patience,
        reset_optim_state=True,
        csv_path="upper_bsde2_history.csv"
    )

    upper_p2_solver.save_model(
        file_path="upper_bsde2_checkpoint.pt",
        csv_path="upper_bsde2_history.csv"
    )

    p0_upper, _ = upper_p2_solver.model.get_initial_pair_original_scale()
    p0_upper = float(p0_upper)

    # ==========================================================================
    # 4. Stage III: Original nonlinear ESRE training initialized from bound midpoint
    # ==========================================================================
    orig_bsde = OriginalESREEquation(
        T=T,
        a_0=a_0,
        a_1=a_1,
        c_0=c_0,
        c_1=c_1,
        kappa=kappa,
        theta=theta,
        xi_0=xi_0,
        sigma_xi=sigma_xi,
        b_0=b_0,
        b_1=b_1,
        D_0=D_0,
        gamma_D=gamma_D,
        num_time_interval=num_time_interval,
        branch_sign=branch_sign,
        G=G,
        device=device
    )

    if p0_lower <= 0.0 or p0_upper <= 0.0:
        raise ValueError(f"Initial bounds must be strictly positive, got p0_lower = {p0_lower}, p0_upper = {p0_upper}")
    if p0_lower > p0_upper:
        raise ValueError(f"Lower bound p0_lower ({p0_lower}) cannot exceed upper bound p0_upper ({p0_upper})")

    p0_mid = 0.5 * (float(p0_lower) + float(p0_upper))
    y_init_est = p0_mid
    z_init_est = None

    print(
        f"Converged iterative bounds [{p0_lower:.6f}, {p0_upper:.6f}] | "
        f"Initial original-scale midpoint y_init(0) = P_mid(0) = {y_init_est:.6f}"
    )

    orig_model = NonsharedModel(
        bsde=orig_bsde,
        num_hiddens=num_hiddens,
        y_init_val=y_init_est,
        z_init_val=z_init_est
    )

    orig_solver = BSDESolver(
        bsde=orig_bsde,
        model=orig_model,
        lr=lr,
        batch_size=batch_size,
        valid_size=valid_size,
        num_iterations=num_iterations,
        logging_frequency=logging_frequency,
        patience=patience,
        delta_clip=delta_clip
    )

    orig_history = orig_solver.train(
        num_iterations=num_iterations,
        logging_frequency=logging_frequency,
        lr=lr,
        patience=patience,
        reset_optim_state=True,
        csv_path="orig_esre_bsde_history.csv"
    )

    orig_solver.save_model(
        file_path="orig_esre_bsde_checkpoint.pt",
        csv_path="orig_esre_bsde_history.csv"
    )

    P_orig_0, Lambda_orig_0 = orig_model.get_initial_pair_original_scale()