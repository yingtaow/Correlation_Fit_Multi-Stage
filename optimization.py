import numpy as np
from model import TwoStageIDTModel
from scipy.optimize import least_squares

class OptimizationTools:
    """Optimization utilities for IDT model fitting   
    This class provides genetic algorithm optimization and other
    optimization-related utilities.
    """
    def __init__(self, config=None):
        """Initialize optimization tools with optional configuration       
        Args:
            config: Dictionary containing configuration parameters
        """
        self.config = config or {}
        # Get loss function type from config, default 'linear'
        self.loss_type = self.config.get('loss', {}).get('type', 'linear')
        # Get f_scale parameter from config, default 1.0
        self.f_scale = self.config.get('loss', {}).get('f_scale', 1.0)
        # Parse regularization config (soft xf anchoring: penalty decoupled from robust loss)
        reg_cfg = self.config.get('regularization', {}) or {}
        self.reg_enabled = bool(reg_cfg.get('enabled', False))
        self.reg_targets = dict(reg_cfg.get('targets', {}) or {})
        # Quantified definition of "R² essentially unchanged": allowed upper bound of Log-R² drop
        self.reg_r2_budget = max(0.0, float(reg_cfg.get('r2_budget', 1e-4)))
        # IRLS iterations: convert the robust loss into weights so the quadratic penalty is not truncated
        self.reg_irls_iters = max(1, int(reg_cfg.get('irls_iters', 4)))
        # lambda search interval and bisection rounds: take the largest lambda within the R² budget
        lam_range = reg_cfg.get('lambda_range', [1e-6, 1e6]) or [1e-6, 1e6]
        lam_lo = max(1e-12, float(lam_range[0]))
        lam_hi = max(lam_lo * 10.0, float(lam_range[1]))
        self.reg_lambda_range = (lam_lo, lam_hi)
        self.reg_lambda_search_iters = max(4, int(reg_cfg.get('lambda_search_iters', 14)))
        self.param_names = list(self.config.get('params', []))
        # State: latest total-LS regularization calibration result, written to the result file by the main flow (reset per fuel)
        self.last_reg_info = None
        # State: first-stage temperature-rise data of the current fuel (reset per fuel via set_temperature_data to prevent cross-fuel leakage)
        self.temperature_data = None
    
    def fit_function_1st(self, x, *params):
        """Function for fitting first-stage ignition delay time"""
        p, T, phi, f_molar = x
        # First stage optimization only uses 5 parameters (A1, b1, c1, n1, E1)
        # Create full parameter list with default values for other parameters
        full_params = list(params) + [0.0] * (17 - len(params))  # Pad with zeros for other parameters
        model = TwoStageIDTModel(full_params)
        return model.calculate_idt_1st(p, T, phi, f_molar)
    
    def fit_function_total(self, x, *params):
        """Function for fitting total ignition delay time"""
        p, T, phi, f_molar = x
        model = TwoStageIDTModel(params)
        return model.calculate_idt(p, T, phi, f_molar)
    
    def log_absolute_residuals_1st(self, params, xdata, ydata, epsilon=1e-10):
        """Logarithmic space absolute deviation residual function for first stage"""
        y_pred = self.fit_function_1st(xdata, *params)
        log_residuals = np.log(ydata + epsilon) - np.log(y_pred + epsilon)
        return log_residuals
    
    def log_absolute_residuals_total(self, params, xdata, ydata, epsilon=1e-10):
        """Logarithmic space absolute deviation residual function for total ignition delay time"""
        y_pred = self.fit_function_total(xdata, *params)
        log_residuals = np.log(ydata + epsilon) - np.log(y_pred + epsilon)
        return log_residuals
    
    def objective_function_1st(self, params, xdata, ydata, epsilon=1e-10):
        """Objective function for genetic algorithm optimization for first stage"""
        residuals = self.log_absolute_residuals_1st(params, xdata, ydata, epsilon)
        return np.sum(residuals ** 2)
    
    def objective_function_total(self, params, xdata, ydata, epsilon=1e-10):
        """Objective function for genetic algorithm optimization for total stage        
        """
        residuals = self.log_absolute_residuals_total(params, xdata, ydata, epsilon)
        return np.sum(residuals ** 2)
    
    def calculate_log_r2(self, y_true, y_pred, epsilon=1e-10):
        """Calculate R2 value in logarithmic space"""
        log_y_true = np.log(y_true + epsilon)
        log_y_pred = np.log(y_pred + epsilon)
        log_y_mean = np.mean(log_y_true)
        ss_res = np.sum((log_y_true - log_y_pred) ** 2)
        ss_tot = np.sum((log_y_true - log_y_mean) ** 2)
        return 1 - (ss_res / ss_tot) if ss_tot > 0 else 0
        
    def params_to_log_space(self, params):
        """Convert model-space parameters to optimization space (log-transform selected parameters)"""
        log_params = np.array(params).copy().astype(float)
        # Log-transform A1 (index 0)
        log_params[0] = np.log(max(1e-30, params[0]))  # Prevent log overflow for extremely small values
        # Log-transform Ah (index 5)
        log_params[5] = np.log(max(1e-30, params[5]))
        # Log-transform E1 (index 4)
        log_params[4] = np.log(max(1e-30, params[4]))
        # Log-transform Eh (index 9)
        log_params[9] = np.log(max(1e-30, params[9]))
        # Log-transform C0 (index 15)
        log_params[15] = np.log(max(1e-30, params[15]))
        return log_params
    
    def params_from_log_space(self, log_params):
        """Convert optimization-space parameters back to model space (exponentiation)"""
        params = np.array(log_params).copy().astype(float)
        # Exponentiate to restore A1
        params[0] = np.exp(log_params[0])
        # Exponentiate to restore Ah
        params[5] = np.exp(log_params[5])
        # Exponentiate to restore E1
        params[4] = np.exp(log_params[4])
        # Exponentiate to restore Eh
        params[9] = np.exp(log_params[9])
        # Exponentiate to restore C0
        params[15] = np.exp(log_params[15])
        return params
    
    def bounds_to_log_space(self, bounds):
        """Convert model-space parameter bounds to optimization-space bounds"""
        # Check the data structure of bounds
        if hasattr(bounds, '__len__') and len(bounds) == 2 and all(isinstance(b, (list, np.ndarray)) for b in bounds):
            # If bounds is a pair of lists/arrays representing lower and upper bounds
            low_bounds, high_bounds = bounds
            log_low_bounds = []
            log_high_bounds = []
            
            for i in range(len(low_bounds)):
                if i < len(low_bounds) and i < len(high_bounds):
                    # Ensure values are floats
                    try:
                        low_val = float(low_bounds[i])
                        high_val = float(high_bounds[i])
                        
                        if i in [0, 4, 5, 9, 15]:  # A1, E1, Ah, Eh, C0
                            # Take the logarithm of these parameter bounds
                            log_low = np.log(max(1e-30, low_val))
                            log_high = np.log(max(1e-30, high_val))
                            log_low_bounds.append(log_low)
                            log_high_bounds.append(log_high)
                        else:
                            # Other parameter bounds stay unchanged
                            log_low_bounds.append(low_val)
                            log_high_bounds.append(high_val)
                    except (ValueError, TypeError):
                        # If conversion fails, keep the original values
                        log_low_bounds.append(low_bounds[i])
                        log_high_bounds.append(high_bounds[i])
            
            return (log_low_bounds, log_high_bounds)
        else:
            # Original logic - if bounds is a list of (low, high) tuples
            log_bounds = []
            for i, bound in enumerate(bounds):
                if hasattr(bound, '__len__') and len(bound) == 2:
                    try:
                        # Ensure low and high are floats
                        low = float(bound[0])
                        high = float(bound[1])
                        
                        if i in [0, 4, 5, 9, 15]:  # A1, E1, Ah, Eh, C0
                            # Take the logarithm of these parameter bounds
                            log_low = np.log(max(1e-30, low))
                            log_high = np.log(max(1e-30, high))
                            log_bounds.append((log_low, log_high))
                        else:
                            # Other parameter bounds stay unchanged
                            log_bounds.append((low, high))
                    except (ValueError, TypeError):
                        # If conversion fails, keep the original values
                        log_bounds.append(bound)
            return log_bounds
    
    def objective_function_1st_log_space(self, log_params, xdata, ydata, epsilon=1e-10):
        """Objective function for log-space optimization (first stage)"""
        # First stage has only 5 parameters; create a copy of the parameters
        params = np.array(log_params).copy().astype(float)
        # Convert only the parameters needed by the first stage (A1 and E1)
        params[0] = np.exp(log_params[0])  # Restore A1
        params[4] = np.exp(log_params[4])  # Restore E1
        # Call the original objective function
        return self.objective_function_1st(params, xdata, ydata, epsilon)
    
    def objective_function_total_log_space(self, log_params, xdata, ydata, epsilon=1e-10):
        """Objective function for log-space optimization (total stage)"""
        # Convert optimization-space parameters back to model space
        params = self.params_from_log_space(log_params)
        # Call the original objective function
        return self.objective_function_total(params, xdata, ydata, epsilon)
    
    def genetic_algorithm_optimization_log(self, objective_func, bounds, initial_guess=None, 
                                     population_size=200, num_generations=300, mutation_rate=0.2,
                                     fixed_mask=None):
        """Run genetic algorithm optimization in log space
        
        Parameters:
            objective_func: Objective function taking a parameter vector and returning the fitness value
            bounds: List of parameter bounds, each element is (low, high)
            initial_guess: Initial guess parameter vector
            population_size: Population size
            num_generations: Number of generations
            mutation_rate: Mutation rate
            fixed_mask: Boolean array indicating which variables are fixed (True = fixed, False = optimized)
        """
        # Decide first stage (5 parameters) vs total stage (more) by the number of parameters
        is_first_stage = len(bounds) == 5
        
        # Convert parameter bounds to log space
        log_bounds = self.bounds_to_log_space(bounds)
        
        # Handle fixed-variable mask - added: fixed-variable identification
        num_params = len(bounds)
        if fixed_mask is None:
            fixed_mask = np.zeros(num_params, dtype=bool)  # By default all variables are optimized
        else:
            fixed_mask = np.array(fixed_mask, dtype=bool)
            if len(fixed_mask) != num_params:
                raise ValueError(f"fixed_mask length ({len(fixed_mask)}) must match the number of parameters ({num_params})")  # Ensure the mask length is correct
        
        # Determine indices of variables to optimize - added: only non-fixed variables are optimized
        optimize_indices = np.where(~fixed_mask)[0]
        num_optimize = len(optimize_indices)
        
        if num_optimize == 0:
            # No variables to optimize; return the initial guess directly (if any) - added: avoid the no-variable case
            if initial_guess is not None:
                return initial_guess, objective_func(initial_guess), [], [objective_func(initial_guess)]
            else:
                raise ValueError("No variables to optimize and no initial guess provided")
        
        # Convert the initial guess (if any) to log space
        log_initial_guess = None
        if initial_guess is not None:
            log_initial_guess = np.array(initial_guess).copy().astype(float)
            if is_first_stage:
                # First stage optimizes only A1 and E1; other parameters stay unchanged
                log_initial_guess[0] = np.log(max(1e-30, initial_guess[0]))  # Log-transform A1
                log_initial_guess[4] = np.log(max(1e-30, initial_guess[4]))  # Log-transform E1
            else:
                # Total stage optimizes all parameters
                log_initial_guess = self.params_to_log_space(initial_guess)
        
        # Generate initial population - modified: random values only for non-fixed variables
        np.random.seed(42)
        population = np.empty((population_size, num_params))  # Create empty population array
        
        # Set initial values for fixed variables - added: fixed variables stay unchanged
        if log_initial_guess is not None:
            # Use the initial guess as base values for fixed variables
            for i in range(num_params):
                if fixed_mask[i]:
                    population[:, i] = log_initial_guess[i]
        else:
            # Without an initial guess, fixed variables use the bound midpoints
            log_bounds_np = np.array(log_bounds)
            for i in range(num_params):
                if fixed_mask[i]:
                    mid_value = (log_bounds_np[i][0] + log_bounds_np[i][1]) / 2
                    population[:, i] = mid_value
        
        # Generate random values for variables to optimize - modified: only for non-fixed variables
        for i in optimize_indices:
            low, high = log_bounds[i]
            population[:, i] = np.random.uniform(low, high, population_size)
        
        # If an initial guess exists, replace the first individual
        if log_initial_guess is not None:
            population[0] = log_initial_guess
        
        best_fitness = float('inf')
        best_params = None
        best_params_history = []
        best_fitness_history = []

        for gen in range(num_generations):
            if gen % 10 == 0:
                print(f"GA generation {gen}/{num_generations} - Best fitness: {best_fitness:.6f}")

            # Evaluate fitness
            fitness = np.array([objective_func(ind) for ind in population])
            current_min = np.min(fitness)

            # Elitism
            min_idx = np.argmin(fitness)
            current_best_params = population[min_idx].copy()
            
            # Save the best parameters and fitness of the current generation
            best_params_history.append(current_best_params)
            best_fitness_history.append(current_min)
            
            if current_min < best_fitness:
                best_fitness = current_min
                best_params = current_best_params.copy()

            # Tournament selection
            selected_indices = []
            for _ in range(population_size):
                candidates = np.random.choice(population_size, size=3, replace=False)
                winner = candidates[np.argmin(fitness[candidates])]
                selected_indices.append(winner)
            selected = population[selected_indices]

            # Simulated binary crossover - modified: crossover only on non-fixed variables
            offspring = []
            for i in range(0, population_size, 2):
                p1, p2 = selected[i], selected[i + 1]
                child1, child2 = p1.copy(), p2.copy()
                
                # Crossover only variables to optimize - modified: skip fixed variables
                for j in optimize_indices:
                    if np.random.rand() < 0.5:
                        beta = np.random.uniform(-0.5, 1.5)
                        child1[j] = 0.5 * ((1 + beta) * p1[j] + (1 - beta) * p2[j])
                        child2[j] = 0.5 * ((1 - beta) * p1[j] + (1 + beta) * p2[j])
                        # Clip to bounds immediately after crossover
                        low, high = log_bounds[j]
                        child1[j] = np.clip(child1[j], low, high)
                        child2[j] = np.clip(child2[j], low, high)
                
                offspring.extend([child1, child2])

            # Polynomial mutation - modified: mutation only on non-fixed variables
            for i in range(population_size):
                if np.random.rand() < mutation_rate:
                    # Mutate only variables to optimize - modified: skip fixed variables
                    for j in optimize_indices:
                        low, high = log_bounds[j]
                        delta = np.random.uniform(-0.1, 0.1)
                        offspring[i][j] = np.clip(offspring[i][j] + delta * (high - low), low, high)

            population = np.array(offspring)

        # Use different parameter conversion logic per stage
        if is_first_stage:
            # First stage has only 5 parameters; convert only A1 and E1
            best_params_model_space = np.array(best_params).copy().astype(float)
            best_params_model_space[0] = np.exp(best_params[0])  # Restore A1
            best_params_model_space[4] = np.exp(best_params[4])  # Restore E1
            
            # Convert historical parameters
            best_params_history_model_space = []
            for p in best_params_history:
                params_model = np.array(p).copy().astype(float)
                params_model[0] = np.exp(p[0])  # Restore A1
                params_model[4] = np.exp(p[4])  # Restore E1
                best_params_history_model_space.append(params_model)
        else:
            # Total stage uses the full parameter conversion
            best_params_model_space = self.params_from_log_space(best_params)
            best_params_history_model_space = [self.params_from_log_space(p) for p in best_params_history]

        return best_params_model_space, best_fitness, best_params_history_model_space, best_fitness_history
    
    def _irls_weights(self, residuals, loss_type, f_scale):
        """Convert the robust loss into IRLS weights w_i = rho'(z_i), z_i = (r_i/f_scale)^2"""
        z = (np.asarray(residuals, dtype=float) / max(1e-12, float(f_scale))) ** 2
        z = np.nan_to_num(z, nan=0.0, posinf=1e12, neginf=0.0)
        if loss_type == 'soft_l1':
            w = 1.0 / np.sqrt(1.0 + z)
        elif loss_type == 'huber':
            w = np.where(z <= 1.0, 1.0, 1.0 / np.sqrt(np.maximum(z, 1e-12)))
        elif loss_type == 'cauchy':
            w = 1.0 / (1.0 + z)
        elif loss_type == 'arctan':
            w = 1.0 / (1.0 + z ** 2)
        else:
            w = np.ones_like(z)
        return np.clip(w, 1e-12, 1.0)

    def _ls_total_with_regularization(self, xdata, ydata, full_log_initial,
                                      optimize_indices, reduced_bounds_tuple,
                                      loss_type, f_scale, xf_bounds):
        """Total-stage least-squares optimization with soft xf anchoring (IRLS decoupling + R² budget)

        Goal: subject to the Log-R² drop not exceeding r2_budget (i.e. "R² essentially unchanged"),
        take the largest possible lambda so that xf stays as close to target as possible.

        Implementation notes:
        1) The penalty sqrt(lambda*N)*(xf-target)/delta enters the objective independently as a quadratic term,
           outside the robust loss, avoiding lambda becoming ineffective due to soft_l1 gradient saturation at large deviations;
        2) Data residuals are weighted by IRLS weights w_i = rho'(z_i) and solved with loss='linear',
           equivalent to the original robust loss, but the penalty term is no longer truncated;
        3) The outer loop bisects log10(lambda); feasibility requires Log-R² drop <= r2_budget.

        delta is not given by config; it automatically takes half the xf bound range width and only normalizes the penalty scale.
        No regularization in the GA stage; regularization applies only to the total-stage LS fine convergence.
        """
        target = float(self.reg_targets['xf'])
        xf_idx = self.param_names.index('xf') if 'xf' in self.param_names else 16
        n_points = len(ydata)
        low_bounds, high_bounds = reduced_bounds_tuple

        # delta: half the xf bound range width (only a penalty normalization scale, not a hard bound)
        xf_lo, xf_hi = float(xf_bounds[0]), float(xf_bounds[1])
        delta = 0.5 * abs(xf_hi - xf_lo)
        if not np.isfinite(delta) or delta <= 1e-12:
            delta = 1e-6
        target = float(np.clip(target, min(xf_lo, xf_hi), max(xf_lo, xf_hi)))

        # Log-R² denominator: convert the SSE increment into an R² drop
        log_y = np.log(np.asarray(ydata, dtype=float) + 1e-10)
        sst = float(np.sum((log_y - np.mean(log_y)) ** 2))
        if not np.isfinite(sst) or sst <= 0:
            sst = 1.0

        def solve_irls(lam, log_start, max_irls):
            log_cur = log_start.copy()
            w = np.ones(n_points, dtype=float)
            for it in range(max_irls):
                def residuals(reduced_log_params):
                    full = log_cur.copy()
                    full[optimize_indices] = reduced_log_params
                    mp = self.params_from_log_space(full)
                    r = self.log_absolute_residuals_total(mp, xdata, ydata)
                    # The penalty term is always quadratic and excluded from the robust loss
                    pen = np.sqrt(lam * n_points) * (mp[xf_idx] - target) / delta
                    return np.append(np.sqrt(w) * r, pen)

                result = least_squares(
                    residuals,
                    log_cur[optimize_indices],
                    bounds=(low_bounds, high_bounds),
                    loss='linear',
                    ftol=1e-10,
                    xtol=1e-10,
                    gtol=1e-10,
                    max_nfev=1000
                )
                new_log = log_cur.copy()
                new_log[optimize_indices] = result.x
                new_params = self.params_from_log_space(new_log)
                new_r = self.log_absolute_residuals_total(new_params, xdata, ydata)
                new_w = self._irls_weights(new_r, loss_type, f_scale)
                converged = np.allclose(new_w, w, rtol=1e-4, atol=1e-8)
                log_cur = new_log
                w = new_w
                if converged and it > 0:
                    break
            params = self.params_from_log_space(log_cur)
            # Fitness uses only the pure data term, consistent with the GA/history Log-R2 metric
            sse = float(self.objective_function_total(params, xdata, ydata))
            return params, sse, log_cur

        # Baseline (lambda=0): pure-data robust fit, the reference for the R² budget
        params_base, sse_base, log_base = solve_irls(
            0.0, full_log_initial.copy(), self.reg_irls_iters)
        xf_base = float(params_base[xf_idx])
        print(f"[xf reg] baseline (lam=0): xf={xf_base:.6f}, pure-data SSE={sse_base:.6g}")

        lam_best = 0.0
        params_best, sse_best, log_best = params_base, sse_base, log_base
        if self.reg_r2_budget > 0:
            lam_lo, lam_hi = self.reg_lambda_range
            # First check whether the search upper bound is still within budget; otherwise bisect the interval
            p_hi, sse_hi, log_hi = solve_irls(lam_hi, log_base, self.reg_irls_iters)
            if (sse_hi - sse_base) / sst <= self.reg_r2_budget:
                lam_best, params_best, sse_best, log_best = lam_hi, p_hi, sse_hi, log_hi
            else:
                for k in range(self.reg_lambda_search_iters):
                    lam_mid = float(np.sqrt(lam_lo * lam_hi))
                    p_mid, sse_mid, log_mid = solve_irls(
                        lam_mid, log_best, self.reg_irls_iters)
                    drop = (sse_mid - sse_base) / sst
                    print(f"[xf reg] search {k + 1}/{self.reg_lambda_search_iters}: "
                          f"lambda={lam_mid:.6g}, xf={float(p_mid[xf_idx]):.6f}, "
                          f"Log-R2 drop={drop:.3e} (budget {self.reg_r2_budget:.3e})")
                    if drop <= self.reg_r2_budget:
                        lam_lo = lam_mid
                        lam_best = lam_mid
                        params_best, sse_best, log_best = p_mid, sse_mid, log_mid
                    else:
                        lam_hi = lam_mid
                    if lam_hi / lam_lo < 1.2:
                        break

        xf_value = float(params_best[xf_idx])
        deviation = abs(xf_value - target)
        r2_drop = (sse_best - sse_base) / sst
        self.last_reg_info = {
            'target': target,
            'delta': float(delta),
            'lam_final': float(lam_best),
            'xf_value': xf_value,
            'deviation': float(deviation),
            'xf_baseline': xf_base,
            'r2_drop': float(r2_drop),
            'r2_budget': float(self.reg_r2_budget),
            'log_r2_baseline': float(1.0 - sse_base / sst),
            'log_r2_final': float(1.0 - sse_best / sst),
            'irls_iters': int(self.reg_irls_iters),
        }
        print(f"[xf reg] final: lambda={lam_best:.6g}, xf={xf_value:.6f} "
              f"(baseline {xf_base:.6f}, target {target:.3f}), |xf-target|={deviation:.6f}")
        print(f"[xf reg] Log-R2: {1.0 - sse_base / sst:.8f} -> {1.0 - sse_best / sst:.8f} "
              f"(drop {r2_drop:.3e} <= budget {self.reg_r2_budget:.3e})")
        return params_best, sse_best

    def least_squares_optimization_log(self, xdata, ydata, initial_guess, bounds, stage='total', fixed_mask=None):
        """Run least-squares optimization in log space
        
        Args:
            xdata: Input data
            ydata: Target data
            initial_guess: Initial parameter guess (model space)
            bounds: Parameter bounds (model space)
            stage: Optimization stage, 'first' or 'total'
            fixed_mask: Boolean array indicating which variables are fixed (True = fixed, False = optimized)
            
        Returns:
            Optimized parameters (model space)
        """
        # Get loss function type and parameters from the class config
        loss_type = self.loss_type
        f_scale = self.f_scale
        
        # Handle the fixed-variable mask
        num_params = len(initial_guess)
        if fixed_mask is None:
            fixed_mask = np.zeros(num_params, dtype=bool)  # By default all variables are optimized
        else:
            fixed_mask = np.array(fixed_mask, dtype=bool)
            if len(fixed_mask) != num_params:
                raise ValueError(f"fixed_mask length ({len(fixed_mask)}) must match the number of parameters ({num_params})")
        
        # Determine indices of variables to optimize
        optimize_indices = np.where(~fixed_mask)[0]
        num_optimize = len(optimize_indices)
        
        if num_optimize == 0:
            # No variables to optimize; return the initial guess directly
            if stage == 'first':
                fitness = self.objective_function_1st(initial_guess, xdata, ydata)
            else:
                fitness = self.objective_function_total(initial_guess, xdata, ydata)
            print(f"No variables to optimize; returning initial guess, fitness: {fitness:.6f}")
            return initial_guess, fitness
        
        # Use stage-dependent parameter conversion logic
        if stage == 'first':
            # First stage has only 5 parameters; convert only A1 and E1
            log_initial_guess = np.array(initial_guess).copy().astype(float)
            log_initial_guess[0] = np.log(max(1e-30, initial_guess[0]))  # Log-transform A1
            log_initial_guess[4] = np.log(max(1e-30, initial_guess[4]))  # Log-transform E1
            
            # Ensure bounds match the initial-guess shape; use only the first 5 parameter bounds
            if isinstance(bounds, tuple) and len(bounds) == 2:
                # If bounds is in (lower_bound, upper_bound) format
                low_bounds, high_bounds = bounds
                # Take and convert only the first 5 parameter bounds
                log_low_bounds = np.array(low_bounds[:5]).copy().astype(float)
                log_high_bounds = np.array(high_bounds[:5]).copy().astype(float)
                
                # Take the logarithm of the bounds that need conversion in the first stage
                log_low_bounds[0] = np.log(max(1e-30, log_low_bounds[0]))  # A1 lower bound
                log_high_bounds[0] = np.log(max(1e-30, log_high_bounds[0]))  # A1 upper bound
                log_low_bounds[4] = np.log(max(1e-30, log_low_bounds[4]))  # E1 lower bound
                log_high_bounds[4] = np.log(max(1e-30, log_high_bounds[4]))  # E1 upper bound
                
                log_bounds_tuple = (log_low_bounds, log_high_bounds)
            else:
                # For other formats, use simple default bounds
                log_bounds_tuple = ([-10, -10, -10, -10, 10], [10, 10, 10, 10, 20])
        else:
            # Total stage uses the full parameter conversion
            log_initial_guess = self.params_to_log_space(initial_guess)
            log_bounds = self.bounds_to_log_space(bounds)
            
            # Unpack bounds into (low, high) format
            if isinstance(log_bounds, tuple) and len(log_bounds) == 2:
                # If bounds_to_log_space already returned (lower, upper) format
                log_bounds_tuple = log_bounds
            else:
                # If a list of (low, high) tuples was returned
                log_low_bounds = [b[0] for b in log_bounds]
                log_high_bounds = [b[1] for b in log_bounds]
                log_bounds_tuple = (log_low_bounds, log_high_bounds)
        
        # Prepare the initial full parameter vector (log space)
        full_log_initial = log_initial_guess.copy()
        
        # Reduced parameter vector for the optimizer (only parameters to optimize)
        reduced_log_initial = full_log_initial[optimize_indices]
        
        # Reduced bounds for the optimizer
        log_low_bounds, log_high_bounds = log_bounds_tuple
        reduced_log_low = np.array(log_low_bounds)[optimize_indices]
        reduced_log_high = np.array(log_high_bounds)[optimize_indices]
        reduced_bounds_tuple = (reduced_log_low, reduced_log_high)
        
        # xf regularization path (total stage only, xf not fixed): outer loop adaptively calibrates lambda
        xf_idx = self.param_names.index('xf') if 'xf' in self.param_names else 16
        if (stage == 'total' and self.reg_enabled and 'xf' in self.reg_targets
                and xf_idx < num_params and not bool(fixed_mask[xf_idx])):
            # delta is derived automatically from the xf bounds (half their difference); no config needed
            if isinstance(bounds, dict):
                xf_bounds = (float(bounds['lower'][xf_idx]), float(bounds['upper'][xf_idx]))
            else:
                xf_bounds = (float(bounds[0][xf_idx]), float(bounds[1][xf_idx]))
            return self._ls_total_with_regularization(
                xdata, ydata, full_log_initial, optimize_indices,
                reduced_bounds_tuple, loss_type, f_scale, xf_bounds)
        
        # Define residual function - takes the reduced parameter vector and rebuilds the full vector
        if stage == 'first':
            # First stage uses only the first 5 parameters
            def residuals(reduced_log_params):
                # Rebuild the full parameter vector
                full_params = full_log_initial.copy()
                full_params[optimize_indices] = reduced_log_params
                
                # Convert from log space back to model space
                model_params = np.array(full_params).copy().astype(float)
                model_params[0] = np.exp(full_params[0])  # Restore A1
                model_params[4] = np.exp(full_params[4])  # Restore E1
                
                return self.log_absolute_residuals_1st(model_params, xdata, ydata)
        else:  # total stage
            def residuals(reduced_log_params):
                # Rebuild the full parameter vector
                full_params = full_log_initial.copy()
                full_params[optimize_indices] = reduced_log_params
                
                # Convert from log space back to model space
                model_params = self.params_from_log_space(full_params)
                
                return self.log_absolute_residuals_total(model_params, xdata, ydata)
        
        # Run least-squares optimization - optimize only the adjustable parameters
        print(f"Running least-squares optimization (log space) with {loss_type} loss function...")
        print(f"Total parameters: {num_params}, fixed parameters: {num_params - num_optimize}, optimized parameters: {num_optimize}")
        
        result = least_squares(
            residuals,
            reduced_log_initial,
            bounds=reduced_bounds_tuple,
            loss=loss_type,  # Loss function type read from config
            f_scale=f_scale,  # Scale parameter read from config
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
            max_nfev=1000
        )
        
        # Rebuild the full optimized parameter vector
        full_optimized_log = full_log_initial.copy()
        full_optimized_log[optimize_indices] = result.x
        
        # Per-stage parameter conversion: transform the full log-space parameters back to model space
        if stage == 'first':
            # First stage has only 5 parameters; convert only A1 and E1
            optimized_params = np.array(full_optimized_log).copy().astype(float)
            optimized_params[0] = np.exp(full_optimized_log[0])  # Restore A1
            optimized_params[4] = np.exp(full_optimized_log[4])  # Restore E1
            # Compute the fitness value
            fitness = self.objective_function_1st(optimized_params, xdata, ydata)
        else:
            # Total stage uses the full parameter conversion
            optimized_params = self.params_from_log_space(full_optimized_log)
            # Compute the fitness value
            fitness = self.objective_function_total(optimized_params, xdata, ydata)
        
        print(f"Least-squares optimization finished, fitness: {fitness:.6f}")
        return optimized_params, fitness

    # ------------------------------------------------------------------
    # First-stage temperature-rise pre-fit (1st_Trise_fit)
    # Calibrate Teq/k/w/u/s with the physical temperature rise (no C0 smoothing) to provide initial values and local bounds for the total fit;
    # temperature-rise residuals do not enter the total IDT objective. C0, like xf, is a tuning parameter and is not calibrated here.
    # ------------------------------------------------------------------
    TRISE_PARAMS = ['Teq', 'k', 'w', 'u', 's']          # Fixed to these 5 parameters, no configuration needed
    TRISE_INDICES = [10, 11, 12, 13, 14]                # Positions in the 17-parameter vector
    TRISE_DRIVERS = {'Teq': 'temperature', 'w': 'temperature',
                     'k': 'pressure', 'u': 'phi', 's': 'fuel_fraction'}
    TRISE_N_STARTS = 4                                   # Number of multi-starts (in-code constant)
    TRISE_RANDOM_SEED = 0                                # Start sampling seed (in-code constant)

    def set_temperature_data(self, data):
        """Call once per fuel (including None) to avoid cross-fuel leakage."""
        self.temperature_data = data

    def analyze_temperature_coverage(self, data):
        """Determine which parameters the temperature-rise data can support; unsupported parameters keep their original global bounds in the total fit.

        Criterion 1: the number of distinct levels of the parameter's driving variable < 3;
        Criterion 2: the lnP/lnφ/lnf factors of the (k,u,s) terms included in the fit are perfectly collinear (rank-deficient design matrix).
        """
        if data is None:
            return {'status': 'skipped', 'released_parameters': list(self.TRISE_PARAMS)}
        p, T, phi, f = [np.asarray(v, dtype=float) for v in data['xdata']]
        # Round to 10 decimals so floating-point noise is not counted as new levels
        unique = {'temperature': len(np.unique(np.round(T, 10))),
                  'pressure': len(np.unique(np.round(p, 10))),
                  'phi': len(np.unique(np.round(phi, 10))),
                  'fuel_fraction': len(np.unique(np.round(f, 10)))}
        released = {name for name, driver in self.TRISE_DRIVERS.items() if unique[driver] < 3}
        # Rank test of the log design matrix: if lnP/lnφ/lnf are exactly linearly related, the power exponents cannot be identified separately
        fitted = [name for name in ('k', 'u', 's') if name not in released]
        rank = None
        if len(fitted) >= 2:
            logs = {'k': np.log(p), 'u': np.log(phi), 's': np.log(f)}
            centered = np.column_stack([logs[name] for name in fitted])
            centered = centered - centered.mean(axis=0)
            scales = np.linalg.norm(centered, axis=0)
            design = np.column_stack([np.ones(len(T)) / np.sqrt(len(T)),
                                      centered / np.where(scales > 0, scales, 1)])
            rank = int(np.linalg.matrix_rank(design, tol=1e-8))
            if rank < len(fitted) + 1:
                released.update(fitted)
        released = [name for name in self.TRISE_PARAMS if name in released]
        if released:
            print('Temperature-rise data insufficient for calibration; these parameters are released to original bounds in the total fit: ' + ', '.join(released))
        return {'status': 'passed' if not released else 'partially_released',
                'N_valid_temperature': len(T), 'unique_levels': unique,
                'log_condition_design_rank': rank, 'released_parameters': released}

    def prefit_temperature_parameters(self, initial, bounds, fixed_mask, released):
        """Calibrate Teq/k/w/u/s: minimize mean((ΔT_model − ΔT_data)²), equally weighted in kelvin, no C0 smoothing.

        Returns (updated 17-parameter vector, report). Parameters in released stay untouched;
        their total-fit bounds are restored to the original global bounds by trise_local_bounds.
        """
        options = self.config.get('1st_Trise_fit', {})
        report = {'enabled': bool(options.get('enabled', False))}
        initial = np.asarray(initial, dtype=float).copy()
        if not report['enabled'] or self.temperature_data is None:
            report['status'] = 'skipped'
            return initial, report
        data = self.temperature_data
        target = np.asarray(data['target'], dtype=float)
        lower, upper = np.asarray(bounds[0], dtype=float), np.asarray(bounds[1], dtype=float)
        fixed = (np.zeros(len(initial), dtype=bool) if fixed_mask is None
                 else np.asarray(fixed_mask, dtype=bool).copy())
        fixed |= lower == upper
        for name in released:
            fixed[self.TRISE_INDICES[self.TRISE_PARAMS.index(name)]] = True
        free = np.array([i for i in self.TRISE_INDICES if not fixed[i]], dtype=int)
        initial[free] = np.clip(initial[free], lower[free], upper[free])

        def predict(params):
            return np.asarray(TwoStageIDTModel(params).calculate_delta_Tcf(
                *data['xdata']))

        scale = np.sqrt(len(target))

        def residual(params):
            # Divide by sqrt(N) so the objective equals MSE; a constant scaling that does not change the minimum
            return (predict(params) - target) / scale

        def rmse(params):
            return float(np.sqrt(np.mean((predict(params) - target) ** 2)))

        best, cost = initial.copy(), float(residual(initial) @ residual(initial))
        if len(free):
            lo, hi = lower[free].copy(), upper[free].copy()
            width = hi - lo

            def decode(unit):
                params = initial.copy()
                params[free] = np.clip(lo + width * unit, lo, hi)
                return params

            rng = np.random.default_rng(self.TRISE_RANDOM_SEED)
            starts = [np.clip((initial[free] - lo) / width, 0, 1)]
            starts += [rng.uniform(0.02, 0.98, len(free)) for _ in range(self.TRISE_N_STARTS - 1)]
            for start in starts:
                result = least_squares(lambda unit: residual(decode(unit)), start,
                                       bounds=(np.zeros(len(free)), np.ones(len(free))),
                                       loss='linear', x_scale='jac')
                candidate = float(result.fun @ result.fun)
                if np.isfinite(candidate) and candidate < cost:
                    best, cost = decode(result.x), candidate
        report.update(N_temperature=len(target),
                      released_parameters=list(released),
                      initial_temperature_RMSE_K=rmse(initial),
                      temperature_RMSE_K=rmse(best),
                      parameters={name: float(best[i])
                                  for name, i in zip(self.TRISE_PARAMS, self.TRISE_INDICES)},
                      status='completed' if len(free) else 'all_fixed')
        # Hitting bounds only warns, does not abort
        touched = []
        for i in free:
            value, low, high = float(best[i]), float(lower[i]), float(upper[i])
            tol = 1e-6 * max(high - low, 1e-30)
            if value - low <= tol or high - value <= tol:
                touched.append(self.TRISE_PARAMS[self.TRISE_INDICES.index(i)])
        if touched:
            print('WARNING: temperature-rise pre-fit parameters hit bounds: ' + ', '.join(touched))
        report['active_bound_parameters'] = touched
        return best, report

    def trise_local_bounds(self, anchors, bounds, released):
        """Tighten unreleased temperature-rise parameters to anchor ± Trise_param_variation_range; others keep the passed-in bounds.

        When an anchor is near 0 the proportional half-width collapses, so fall back to 0.1% of the global span
        to avoid "fitted to zero" being mistaken for "fixed at zero".
        """
        anchors = np.asarray(anchors, dtype=float)
        lower = np.asarray(bounds[0], dtype=float).copy()
        upper = np.asarray(bounds[1], dtype=float).copy()
        global_lower = np.asarray(self.config['bounds']['lower'], dtype=float)
        global_upper = np.asarray(self.config['bounds']['upper'], dtype=float)
        ratio = float(self.config['fitting'].get('Trise_param_variation_range', 0.05))
        records = []
        for name in self.TRISE_PARAMS:
            if name in released:
                continue
            i = self.TRISE_INDICES[self.TRISE_PARAMS.index(name)]
            center = float(anchors[i])
            half = abs(center) * ratio
            if half <= 1e-12 * (global_upper[i] - global_lower[i]):
                half = 0.001 * (global_upper[i] - global_lower[i])
            lower[i] = max(lower[i], global_lower[i], center - half)
            upper[i] = min(upper[i], global_upper[i], center + half)
            if lower[i] > upper[i]:
                raise ValueError(f'Temperature-rise anchoring range of {name} does not intersect the existing bounds.')
            records.append({'parameter': name, 'anchor': center,
                            'total_lower': float(lower[i]), 'total_upper': float(upper[i])})
        return (lower.tolist(), upper.tolist()), records