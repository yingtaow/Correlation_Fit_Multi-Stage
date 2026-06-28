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
        # Get loss function type from config, default is 'linear'
        self.loss_type = self.config.get('loss', {}).get('type', 'linear')
        # Get f_scale parameter from config, default is 1.0
        self.f_scale = self.config.get('loss', {}).get('f_scale', 1.0)
    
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
        """Objective function for genetic algorithm optimization for total stage"""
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
        """Convert model-space parameters to optimization-space (log-transform specific parameters)"""
        log_params = np.array(params).copy().astype(float)
        # Log-transform A1 (index 0)
        log_params[0] = np.log(max(1e-30, params[0]))  # Prevent overflow from log of very small numbers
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
        """Convert optimization-space parameters back to model-space (exponential transform)"""
        params = np.array(log_params).copy().astype(float)
        # Exponential transform to restore A1
        params[0] = np.exp(log_params[0])
        # Exponential transform to restore Ah
        params[5] = np.exp(log_params[5])
        # Exponential transform to restore E1
        params[4] = np.exp(log_params[4])
        # Exponential transform to restore Eh
        params[9] = np.exp(log_params[9])
        # Exponential transform to restore C0
        params[15] = np.exp(log_params[15])
        return params
    
    def bounds_to_log_space(self, bounds):
        """Convert model-space parameter bounds to optimization-space bounds"""
        # Check bounds data structure
        if hasattr(bounds, '__len__') and len(bounds) == 2 and all(isinstance(b, (list, np.ndarray)) for b in bounds):
            # If bounds is a structure of two lists/arrays, representing lower and upper bounds respectively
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
                            # Log-transform bounds for these parameters
                            log_low = np.log(max(1e-30, low_val))
                            log_high = np.log(max(1e-30, high_val))
                            log_low_bounds.append(log_low)
                            log_high_bounds.append(log_high)
                        else:
                            # Keep other parameter bounds unchanged
                            log_low_bounds.append(low_val)
                            log_high_bounds.append(high_val)
                    except (ValueError, TypeError):
                        # If conversion fails, keep original values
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
                            # Log-transform bounds for these parameters
                            log_low = np.log(max(1e-30, low))
                            log_high = np.log(max(1e-30, high))
                            log_bounds.append((log_low, log_high))
                        else:
                            # Keep other parameter bounds unchanged
                            log_bounds.append((low, high))
                    except (ValueError, TypeError):
                        # If conversion fails, keep original values
                        log_bounds.append(bound)
            return log_bounds
    
    def objective_function_1st_log_space(self, log_params, xdata, ydata, epsilon=1e-10):
        """Objective function for log-space optimization (first stage)"""
        # First stage has only 5 parameters, create parameter copy
        params = np.array(log_params).copy().astype(float)
        # Only transform parameters needed for first stage (A1 and E1)
        params[0] = np.exp(log_params[0])  # Restore A1
        params[4] = np.exp(log_params[4])  # Restore E1
        # Call original objective function
        return self.objective_function_1st(params, xdata, ydata, epsilon)
    
    def objective_function_total_log_space(self, log_params, xdata, ydata, epsilon=1e-10):
        """Objective function for log-space optimization (total stage)"""
        # Convert optimization-space parameters back to model-space
        params = self.params_from_log_space(log_params)
        # Call original objective function
        return self.objective_function_total(params, xdata, ydata, epsilon)
    
    def genetic_algorithm_optimization_log(self, objective_func, bounds, initial_guess=None, 
                                     population_size=200, num_generations=300, mutation_rate=0.2,
                                     fixed_mask=None):
        """Perform genetic algorithm optimization in log-space
        
        Args:
            objective_func: Objective function that takes parameter vector and returns fitness value
            bounds: Parameter bounds list, each element is (low, high)
            initial_guess: Initial guess parameter vector
            population_size: Population size
            num_generations: Number of generations
            mutation_rate: Mutation rate
            fixed_mask: Boolean array indicating which variables are fixed (True=fixed, False=optimized)
        """
        # Determine if first stage (5 parameters) or total stage (more parameters) based on parameter count
        is_first_stage = len(bounds) == 5
        
        # Convert parameter bounds to log-space
        log_bounds = self.bounds_to_log_space(bounds)
        
        # Handle fixed variable mask - add fixed variable identification
        num_params = len(bounds)
        if fixed_mask is None:
            fixed_mask = np.zeros(num_params, dtype=bool)  # Default: all variables are optimized
        else:
            fixed_mask = np.array(fixed_mask, dtype=bool)
            if len(fixed_mask) != num_params:
                raise ValueError(f"fixed_mask length ({len(fixed_mask)}) must match parameter count ({num_params})")  # Ensure mask length is correct
        
        # Determine variable indices to optimize - only optimize non-fixed variables
        optimize_indices = np.where(~fixed_mask)[0]
        num_optimize = len(optimize_indices)
        
        if num_optimize == 0:
            # No variables to optimize, return initial guess directly (if provided) - avoid case with no variables to optimize
            if initial_guess is not None:
                return initial_guess, objective_func(initial_guess), [], [objective_func(initial_guess)]
            else:
                raise ValueError("No variables to optimize and no initial guess provided")
        
        # Convert initial guess (if provided) to log-space
        log_initial_guess = None
        if initial_guess is not None:
            log_initial_guess = np.array(initial_guess).copy().astype(float)
            if is_first_stage:
                # First stage only optimizes A1 and E1, other parameters remain unchanged
                log_initial_guess[0] = np.log(max(1e-30, initial_guess[0]))  # Log-transform A1
                log_initial_guess[4] = np.log(max(1e-30, initial_guess[4]))  # Log-transform E1
            else:
                # Total stage optimizes all parameters
                log_initial_guess = self.params_to_log_space(initial_guess)
        
        # Generate initial population - only generate random values for non-fixed variables
        np.random.seed(42)
        population = np.empty((population_size, num_params))  # Create empty population array
        
        # Set initial values for fixed variables - fixed variables remain unchanged
        if log_initial_guess is not None:
            # Use initial guess as base values for fixed variables
            for i in range(num_params):
                if fixed_mask[i]:
                    population[:, i] = log_initial_guess[i]
        else:
            # If no initial guess, fixed variables use midpoint of bounds
            log_bounds_np = np.array(log_bounds)
            for i in range(num_params):
                if fixed_mask[i]:
                    mid_value = (log_bounds_np[i][0] + log_bounds_np[i][1]) / 2
                    population[:, i] = mid_value
        
        # Generate random values for variables to optimize - only for non-fixed variables
        for i in optimize_indices:
            low, high = log_bounds[i]
            population[:, i] = np.random.uniform(low, high, population_size)
        
        # If initial guess exists, replace the first individual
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

            # Elitism preservation
            min_idx = np.argmin(fitness)
            current_best_params = population[min_idx].copy()
            
            # Save best parameters and fitness of current generation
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

            # Simulated binary crossover - only for non-fixed variables
            offspring = []
            for i in range(0, population_size, 2):
                p1, p2 = selected[i], selected[i + 1]
                child1, child2 = p1.copy(), p2.copy()
                
                # Only crossover variables to optimize - skip fixed variables
                for j in optimize_indices:
                    if np.random.rand() < 0.5:
                        beta = np.random.uniform(-0.5, 1.5)
                        child1[j] = 0.5 * ((1 + beta) * p1[j] + (1 - beta) * p2[j])
                        child2[j] = 0.5 * ((1 - beta) * p1[j] + (1 + beta) * p2[j])
                        # Perform boundary check immediately after crossover
                        low, high = log_bounds[j]
                        child1[j] = np.clip(child1[j], low, high)
                        child2[j] = np.clip(child2[j], low, high)
                
                offspring.extend([child1, child2])

            # Polynomial mutation - only for non-fixed variables
            for i in range(population_size):
                if np.random.rand() < mutation_rate:
                    # Only mutate variables to optimize - skip fixed variables
                    for j in optimize_indices:
                        low, high = log_bounds[j]
                        delta = np.random.uniform(-0.1, 0.1)
                        offspring[i][j] = np.clip(offspring[i][j] + delta * (high - low), low, high)

            population = np.array(offspring)

        # Use different parameter conversion logic depending on stage
        if is_first_stage:
            # First stage has only 5 parameters, only convert A1 and E1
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
            # Total stage uses full parameter conversion
            best_params_model_space = self.params_from_log_space(best_params)
            best_params_history_model_space = [self.params_from_log_space(p) for p in best_params_history]

        return best_params_model_space, best_fitness, best_params_history_model_space, best_fitness_history
    
    def least_squares_optimization_log(self, xdata, ydata, initial_guess, bounds, stage='total', fixed_mask=None):
        """Perform least squares optimization in log-space
        
        Args:
            xdata: Input data
            ydata: Target data
            initial_guess: Initial parameter guess (model-space)
            bounds: Parameter bounds (model-space)
            stage: Optimization stage, 'first' or 'total'
            fixed_mask: Boolean array indicating which variables are fixed (True=fixed, False=optimized)
            
        Returns:
            Optimized parameters (model-space)
        """
        # Get loss function type and parameters from class configuration
        loss_type = self.loss_type
        f_scale = self.f_scale
        
        # Handle fixed variable mask
        num_params = len(initial_guess)
        if fixed_mask is None:
            fixed_mask = np.zeros(num_params, dtype=bool)  # Default: all variables are optimized
        else:
            fixed_mask = np.array(fixed_mask, dtype=bool)
            if len(fixed_mask) != num_params:
                raise ValueError(f"fixed_mask length ({len(fixed_mask)}) must match parameter count ({num_params})")
        
        # Determine variable indices to optimize
        optimize_indices = np.where(~fixed_mask)[0]
        num_optimize = len(optimize_indices)
        
        if num_optimize == 0:
            # No variables to optimize, return initial guess directly
            if stage == 'first':
                fitness = self.objective_function_1st(initial_guess, xdata, ydata)
            else:
                fitness = self.objective_function_total(initial_guess, xdata, ydata)
            print(f"No variables to optimize, returning initial guess, fitness value: {fitness:.6f}")
            return initial_guess, fitness
        
        # Use different parameter conversion logic depending on stage
        if stage == 'first':
            # First stage has only 5 parameters, only convert A1 and E1
            log_initial_guess = np.array(initial_guess).copy().astype(float)
            log_initial_guess[0] = np.log(max(1e-30, initial_guess[0]))  # Log-transform A1
            log_initial_guess[4] = np.log(max(1e-30, initial_guess[4]))  # Log-transform E1
            
            # Ensure bounds match initial guess shape, only use bounds for first 5 parameters
            if isinstance(bounds, tuple) and len(bounds) == 2:
                # If bounds is in (lower_bound, upper_bound) format
                low_bounds, high_bounds = bounds
                # Only take bounds for first 5 parameters and convert
                log_low_bounds = np.array(low_bounds[:5]).copy().astype(float)
                log_high_bounds = np.array(high_bounds[:5]).copy().astype(float)
                
                # Log-transform bounds for parameters that need conversion in first stage
                log_low_bounds[0] = np.log(max(1e-30, log_low_bounds[0]))  # A1 lower bound
                log_high_bounds[0] = np.log(max(1e-30, log_high_bounds[0]))  # A1 upper bound
                log_low_bounds[4] = np.log(max(1e-30, log_low_bounds[4]))  # E1 lower bound
                log_high_bounds[4] = np.log(max(1e-30, log_high_bounds[4]))  # E1 upper bound
                
                log_bounds_tuple = (log_low_bounds, log_high_bounds)
            else:
                # If other format, use simple default bounds
                log_bounds_tuple = ([-10, -10, -10, -10, 10], [10, 10, 10, 10, 20])
        else:
            # Total stage uses full parameter conversion
            log_initial_guess = self.params_to_log_space(initial_guess)
            log_bounds = self.bounds_to_log_space(bounds)
            
            # Unpack bounds to (lower, upper) format
            if isinstance(log_bounds, tuple) and len(log_bounds) == 2:
                # If bounds_to_log_space already returned (lower, upper) format
                log_bounds_tuple = log_bounds
            else:
                # If it returned a list of (low, high) tuples
                log_low_bounds = [b[0] for b in log_bounds]
                log_high_bounds = [b[1] for b in log_bounds]
                log_bounds_tuple = (log_low_bounds, log_high_bounds)
        
        # Prepare initial values for full parameter vector (log-space)
        full_log_initial = log_initial_guess.copy()
        
        # Reduced parameter vector for optimizer (only contains parameters to optimize)
        reduced_log_initial = full_log_initial[optimize_indices]
        
        # Reduced bounds for optimizer
        log_low_bounds, log_high_bounds = log_bounds_tuple
        reduced_log_low = np.array(log_low_bounds)[optimize_indices]
        reduced_log_high = np.array(log_high_bounds)[optimize_indices]
        reduced_bounds_tuple = (reduced_log_low, reduced_log_high)
        
        # Define residual function - accepts reduced parameter vector and rebuilds full parameter vector
        if stage == 'first':
            # First stage only uses first 5 parameters
            def residuals(reduced_log_params):
                # Rebuild full parameter vector
                full_params = full_log_initial.copy()
                full_params[optimize_indices] = reduced_log_params
                
                # Convert log-space back to model-space
                model_params = np.array(full_params).copy().astype(float)
                model_params[0] = np.exp(full_params[0])  # Restore A1
                model_params[4] = np.exp(full_params[4])  # Restore E1
                
                return self.log_absolute_residuals_1st(model_params, xdata, ydata)
        else:  # total stage
            def residuals(reduced_log_params):
                # Rebuild full parameter vector
                full_params = full_log_initial.copy()
                full_params[optimize_indices] = reduced_log_params
                
                # Convert log-space back to model-space
                model_params = self.params_from_log_space(full_params)
                
                return self.log_absolute_residuals_total(model_params, xdata, ydata)
        
        # Perform least squares optimization - only optimize parameters that need adjustment
        print(f"Performing least squares optimization (log-space) with {loss_type} loss function...")
        print(f"Total parameters: {num_params}, Fixed parameters: {num_params - num_optimize}, Optimized parameters: {num_optimize}")
        
        result = least_squares(
            residuals,
            reduced_log_initial,
            bounds=reduced_bounds_tuple,
            loss=loss_type,  # Loss function type read from configuration
            f_scale=f_scale,  # Scale parameter read from configuration
            ftol=1e-10,
            xtol=1e-10,
            gtol=1e-10,
            max_nfev=1000
        )
        
        # Rebuild full optimized parameter vector
        full_optimized_log = full_log_initial.copy()
        full_optimized_log[optimize_indices] = result.x
        
        # Use different parameter conversion logic depending on stage to convert full log-space parameters back to model-space
        if stage == 'first':
            # First stage has only 5 parameters, only convert A1 and E1
            optimized_params = np.array(full_optimized_log).copy().astype(float)
            optimized_params[0] = np.exp(full_optimized_log[0])  # Restore A1
            optimized_params[4] = np.exp(full_optimized_log[4])  # Restore E1
            # Calculate fitness value
            fitness = self.objective_function_1st(optimized_params, xdata, ydata)
        else:
            # Total stage uses full parameter conversion
            optimized_params = self.params_from_log_space(full_optimized_log)
            # Calculate fitness value
            fitness = self.objective_function_total(optimized_params, xdata, ydata)
        
        print(f"Least squares optimization completed, fitness value: {fitness:.6f}")
        return optimized_params, fitness