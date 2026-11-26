import numpy as np
import os
import traceback
import pandas as pd

from model import TwoStageIDTModel
from optimization import OptimizationTools
from data_processor import DataProcessor
from plotter import IDTPlotter

class IDTFitter:
    """Ignition Delay Time Fitter
    Main class that coordinates the fitting process using the model, 
    optimization tools, and data processor.
    """
    def __init__(self, config_path='fit_config.yaml'):
        # Resolve relative config paths against the script directory so the script runs from any working directory
        if not os.path.isabs(config_path):
            config_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), config_path)
        # Initialize data processor
        self.data_processor = DataProcessor(config_path)
        self.config = self.data_processor.config
        
        # Extract configuration parameters
        self.initial_guesses = self.config['initial_guesses']
        self.bounds = self.config['bounds']
        self.params = self.config['params']
        self.fix_params = self.config['Fix_params']
        # Fitting mode switch: True = two-stage (17 params), False = single-stage (5 params)
        self.two_stage = self.config.get('two_stage', True)
        
        # Initialize optimization method variables
        self.optimization_method_1st = ""
        self.optimization_method_total = ""
        # Alternative result: keep the LS result when its Log-R2 loses in the dual-method flow (GA selected); None means no alternative
        self.alt_popt_1st = None
        self.alt_popt_total = None
        self.alt_log_r2_1st = None
        self.alt_log_r2_total = None
        # Whether the regularization info corresponds to the current final result: True only when the total-stage LS result is selected
        self.reg_info_selected = False
        # First-stage temperature-rise prefit state (reset per fuel)
        self.temperature_prefit_report = None
        self.trise_bound_records = []
        
        # Initialize fitting parameters from configuration
        # IDT_1st_TempHi optional: falls back to the temperature of the minimum IDT_1st when missing (see process_fuel)
        # IDT_single_TempLo optional: used only in single-stage mode; keeps all data points when missing
        temp_hi = self.config['fitting'].get('IDT_1st_TempHi', None)
        temp_lo = self.config['fitting'].get('IDT_single_TempLo', None)
        self.fitting = {
            'min_data_points': int(self.config['fitting']['min_data_points']),
            # Pass the fitting-mode flag for the plotter to use
            'two_stage': self.two_stage,
            'first_stage_threshold': float(self.config['fitting']['first_stage_threshold']),
            # Add parameter variation range from configuration
            'param_variation_range': float(self.config['fitting']['param_variation_range']),
            'IDT_1st_TempHi': float(temp_hi) if temp_hi is not None else None,
            'IDT_single_TempLo': float(temp_lo) if temp_lo is not None else None,
            'epsilon': 1e-10
        }
        
        # load genetic algorithm configuration
        if 'genetic_algorithm' in self.config:
            self.genetic_algorithm = self.config['genetic_algorithm'].copy()
            # check required genetic algorithm configuration keys
            required_config_keys = [
                'population_size', 'num_generations', 'mutation_rate',
                'use_ga_for_1st_stage', 'use_ga_for_total_stage',
                'use_both_methods_for_1st_stage', 'use_both_methods_for_total_stage'
            ]
            missing_keys = [key for key in required_config_keys if key not in self.genetic_algorithm]
            if missing_keys:
                print(f"warning: missing required genetic_algorithm configuration keys: {', '.join(missing_keys)}")
                print("please ensure the config file contains all necessary genetic_algorithm configuration items to avoid potential errors.")
    
        else:
            self.genetic_algorithm = None
            print("missing genetic_algorithm input")
        
        # Plotting parameters are now managed in the Plotter class
        # This avoids duplication and centralizes plotting configuration
        
        # Initialize optimization tools with configuration
        # including genetic algorithm configuration, objective function for first stage, and total stage
        self.optimization_tools = OptimizationTools(config=self.config)
        
        # Get result directory from configuration
        self.result_dir = self.config['paths']['result_dir']
        
        # Initialize plotter
        # Use the Plotter class; no longer pass duplicated plotting parameters
        self.plotter = IDTPlotter(result_dir=self.result_dir)
        
        # Initialize model instance with initial guesses from configuration
        self.model = TwoStageIDTModel(self.initial_guesses)
    
    # Fitting and objective functions are in optimization.py
    
    def process_fuel(self, fuel):
        """Process a single fuel"""
        print(f"\nProcessing fuel: {fuel}")
        # Reset alternative results independently per fuel to prevent cross-fuel leakage
        self.alt_popt_1st = None
        self.alt_popt_total = None
        self.alt_log_r2_1st = None
        self.alt_log_r2_total = None
        # Reset the regularization self-calibration state to prevent cross-fuel leakage
        self.optimization_tools.last_reg_info = None
        self.reg_info_selected = False
        # Reset the temperature-rise prefit state to prevent cross-fuel leakage
        self.temperature_prefit_report = None
        self.trise_bound_records = []
        self.optimization_tools.set_temperature_data(None)
        
        # Check if result file exists for this fuel
        result_file_path = os.path.join(self.result_dir, f"fit_results_{fuel}.txt")
        initial_guess_total = self.initial_guesses.copy()
        
        if os.path.exists(result_file_path):
            print(f"Found existing result file: {result_file_path}")
            print("Reading parameters from existing result file as initial guesses...")
            
            try:
                with open(result_file_path, 'r') as f:
                    lines = f.readlines()
                    
                # Find the line containing "Total ignition delay time fitting parameters:"
                start_idx = None
                for i, line in enumerate(lines):
                    if "Total ignition delay time fitting parameters:" in line:
                        start_idx = i + 1
                        break
                
                if start_idx is not None:
                    # Read parameters from start_idx to start_idx + 17 (A1 to xf)
                    param_values = []
                    param_names = ['A1', 'b1', 'c1', 'n1', 'E1', 'Ah', 'bh', 'ch', 'nh', 'Eh', 'Teq', 'k', 'w', 'u', 's', 'C0', 'xf']
                    
                    for i in range(start_idx, start_idx + 17):
                        if i < len(lines):
                            line = lines[i].strip()
                            if '=' in line:
                                value = float(line.split('=')[1].strip())
                                param_values.append(value)
                    
                    if len(param_values) == 17:
                        initial_guess_total = param_values
                        print("Successfully read parameters from result file.")
                        print(f"Initial guesses for total stage: {initial_guess_total}")
                    else:
                        print(f"Warning: Found only {len(param_values)} parameters in result file, expected 17. Using default initial guesses.")
                else:
                    print("Warning: Could not find 'Total ignition delay time fitting parameters:' in result file. Using default initial guesses.")
            except Exception as e:
                print(f"Error reading result file: {str(e)}. Using default initial guesses.")
        else:
            print("No existing result file found, using default initial guesses.")
        
        # Get fuel data from data processor
        fuel_df = self.data_processor.get_fuel_data(fuel)
        # Get fixed_mask for 1st and total stage
        # fixed_mask_1st: length is 5, True for fixed parameters in 1st stage
        # fixed_mask_total: length is 17, True for fixed parameters in total stage

        fixed_mask_1st = [param in self.fix_params for param in self.params[0:5]]
        fixed_mask_total = [param in self.fix_params for param in self.params]
        
        try:
            # Prepare original fitting data from fuel_df
            xdata, idt_1st_data, idt_total_data = self.data_processor.prepare_fitting_data(fuel_df)
            
            # Single-stage mode: use IDT_total data as IDT_1st data for the 5-parameter fit, ignoring IDT_1st in the csv
            if not self.two_stage:
                print("Single stage mode: using IDT_total data as IDT_1st for 5-parameter fitting")
                idt_1st_data = idt_total_data
            
            # select fitting data: two-stage mode filters IDT_1st magnitude with first_stage_threshold;
            # single-stage mode applies no magnitude filter, excluding only NaN data points
            if self.two_stage:
                threshold = self.fitting['first_stage_threshold']
                # When IDT_1st is nearly equal to IDT_total there is no independent first-stage ignition,
                # so the point actually records the total IDT and must not enter the 1st-stage fit
                is_distinct_1st = np.abs(idt_1st_data - idt_total_data) >= (threshold / 4.0)
                idt_1st_data = np.where(
                    (idt_1st_data > 2 * threshold) & is_distinct_1st, idt_1st_data, 0.0)
                mask_1st = idt_1st_data > 0.0
            else:
                mask_1st = np.isfinite(idt_1st_data) & (idt_1st_data > 0)
            
            # Use IDT_1st_TempHi from config file instead of calculating min_idt_temp
            if np.any(mask_1st):
                # Get the temperatures where mask_1st is True
                temperatures = xdata[1][mask_1st]  #  xdata[1] contains temperatures
                idt_1st_values = idt_1st_data[mask_1st]
                
                # Get IDT_1st_TempHi from configuration
                idt_1st_temp_hi = self.fitting.get('IDT_1st_TempHi', None)
                
                # If IDT_1st_TempHi is not set in config, fall back to original method
                if idt_1st_temp_hi is None and self.two_stage:
                    print("Warning: IDT_1st_TempHi not found in config, falling back to minimum IDT_1st method")
                    # Find the index of the minimum IDT_1st value
                    min_idt_index = np.argmin(idt_1st_values)
                    # Get the temperature corresponding to the minimum IDT_1st value
                    idt_1st_temp_hi = temperatures[min_idt_index]
                
                if self.two_stage:
                    # Two-stage mode: apply a high-temperature cutoff, keeping low-T data with T < IDT_1st_TempHi (NTC region)
                    temperature_mask = temperatures < idt_1st_temp_hi
                else:
                    # Single-stage mode: apply a low-temperature cutoff, keeping high-T data with T > IDT_single_TempLo
                    idt_single_temp_lo = self.fitting.get('IDT_single_TempLo', None)
                    if idt_single_temp_lo is None:
                        print("Warning: IDT_single_TempLo not found in config, keeping all data points")
                        temperature_mask = np.ones_like(temperatures, dtype=bool)
                    else:
                        temperature_mask = temperatures > idt_single_temp_lo
                
                # Apply the temperature mask to get the final fitting data
                xdata_1st = (xdata[0][mask_1st][temperature_mask],  # Pressure
                           xdata[1][mask_1st][temperature_mask],  # Temperature
                           xdata[2][mask_1st][temperature_mask],  # phi
                           xdata[3][mask_1st][temperature_mask])  # fuel_molar_fraction
                idt_1st_data_fit = idt_1st_values[temperature_mask]
            else:
                # If no data points pass the initial mask, set empty arrays
                xdata_1st = (np.array([]), np.array([]), np.array([]), np.array([]))
                idt_1st_data_fit = np.array([])
            
            # Initial guesses and bounds for first stage fitting parameters
            initial_guess_1st = initial_guess_total[0:5]
            bounds_1st = (self.bounds['lower'][0:5], self.bounds['upper'][0:5])         
                       
            # Data-point count check: two-stage requires >= min_data_points; single-stage does not use
            # min_data_points and only requires at least 1 point (empty data would raise an error)
            min_required_points = max(1, self.fitting['min_data_points']) if self.two_stage else 1
            if len(idt_1st_data_fit) < min_required_points:
                data_label = "IDT_1st/ms" if self.two_stage else "IDT_total/ms"
                print(f"Warning: No enough data points for {fuel} after filtering {data_label}, skipping fitting")
                popt_1st = np.array(initial_guess_1st)
                r2_1st = 0.0
                log_r2_1st = 0.0
                self.optimization_method_1st = "Insufficient data"

                # Use parameter variation range from configuration
                lower_rest = self.bounds['lower']
                upper_rest = self.bounds['upper']
                bounds_total = (lower_rest, upper_rest)
            else:
                print(f"Fitting first stage ignition delay time...")
                # Check if we should use both methods
                if self.genetic_algorithm['use_both_methods_for_1st_stage']:
                    print("Using both Genetic Algorithm and Least Squares for first stage optimization...")
                    print("Optimization order: GA then LS")
                    
                    # Convert bounds to tuple format for GA
                    ga_bounds_1st = [(float(bounds_1st[0][i]), float(bounds_1st[1][i])) for i in range(len(initial_guess_1st))]
                    # Define the objective function in logarithmic space
                    obj_func_log = lambda log_params: self.optimization_tools.objective_function_1st_log_space(log_params, xdata_1st, idt_1st_data_fit)
                    
                    # Store optimization method information
                    self.optimization_method_1st = ""
                    
                    # First use GA in logarithmic space
                    print("Step 1: Running Genetic Algorithm in logarithmic space...")
                    ga_result, _, _, _ = self.optimization_tools.genetic_algorithm_optimization_log(
                        obj_func_log, ga_bounds_1st, initial_guess=initial_guess_1st,
                        population_size=self.genetic_algorithm['population_size'],
                        num_generations=self.genetic_algorithm['num_generations'],
                        mutation_rate=self.genetic_algorithm['mutation_rate'],
                        fixed_mask=fixed_mask_1st
                    )
                    print(f"GA result for first stage: {ga_result}")
                    
                    # Compute the Logarithmic space R2 of the GA result
                    y_fit_ga_1st = self.optimization_tools.fit_function_1st(xdata_1st, *ga_result)
                    log_r2_ga_1st = self.optimization_tools.calculate_log_r2(
                        idt_1st_data_fit, y_fit_ga_1st, self.fitting['epsilon']
                    )
                    print(f"GA Logarithmic space R2: {log_r2_ga_1st}")
                    
                    # Then use LS in logarithmic space with GA result as initial guess
                    print("Step 2: Running Least Squares in logarithmic space with GA result as initial guess...")
                    ls_result, ls_fitness = self.optimization_tools.least_squares_optimization_log(
                        xdata_1st, idt_1st_data_fit, ga_result, bounds_1st, stage='first', fixed_mask=fixed_mask_1st
                    )
                    
                    # Compute the Logarithmic space R2 of the LS result
                    y_fit_ls_1st = self.optimization_tools.fit_function_1st(xdata_1st, *ls_result)
                    log_r2_ls_1st = self.optimization_tools.calculate_log_r2(
                        idt_1st_data_fit, y_fit_ls_1st, self.fitting['epsilon']
                    )
                    print(f"Least Squares result for first stage: {ls_result}")
                    print(f"Least Squares fitness: {ls_fitness}")
                    print(f"Least Squares Logarithmic space R2: {log_r2_ls_1st}")
                    
                    # Compare R2 values and select the better result
                    if log_r2_ls_1st > log_r2_ga_1st:
                        popt_1st = ls_result
                        self.optimization_method_1st = "Least Squares in logarithmic space (after GA)"
                        print(f"Selected Least Squares result with higher R2: {log_r2_ls_1st}")
                    else:
                        popt_1st = ga_result
                        self.optimization_method_1st = "Genetic Algorithm in logarithmic space"
                        # LS lost: keep it as an alternative result, output it and add a second curve in the plots
                        self.alt_popt_1st = np.array(ls_result)
                        self.alt_log_r2_1st = log_r2_ls_1st
                        print(f"Selected GA result with higher R2: {log_r2_ga_1st}")
                        print(f"Alternative Least Squares result (Log R2 = {log_r2_ls_1st}) kept for comparison")
                    
                # Legacy behavior - single method
                elif self.genetic_algorithm['use_ga_for_1st_stage']:
                    self.optimization_method_1st = "Genetic Algorithm in logarithmic space"
                    print("Using Genetic Algorithm in logarithmic space for first stage optimization...")
                    # Convert bounds to tuple format for GA
                    ga_bounds_1st = [(float(bounds_1st[0][i]), float(bounds_1st[1][i])) for i in range(len(initial_guess_1st))]
                    
                    # Define objective function in logarithmic space
                    obj_func_log = lambda log_params: self.optimization_tools.objective_function_1st_log_space(log_params, xdata_1st, idt_1st_data_fit)
                    
                    # Run genetic algorithm optimization in logarithmic space
                    popt_1st, best_fitness, params_history, fitness_history = self.optimization_tools.genetic_algorithm_optimization_log(
                        obj_func_log, ga_bounds_1st, initial_guess=initial_guess_1st,
                        population_size=self.genetic_algorithm['population_size'],
                        num_generations=self.genetic_algorithm['num_generations'],
                        mutation_rate=self.genetic_algorithm['mutation_rate'],
                        fixed_mask=fixed_mask_1st
                    )
                else:
                    self.optimization_method_1st = "Least Squares in logarithmic space"
                    print("Using Least Squares in logarithmic space for first stage optimization...")
                    # Use least_squares_optimization_log to optimize
                    popt_1st, fitness = self.optimization_tools.least_squares_optimization_log(
                        xdata_1st, idt_1st_data_fit, initial_guess_1st, bounds_1st, stage='first', fixed_mask=fixed_mask_1st
                    )
                
                # Calculate R2 values
                y_fit_1st = self.optimization_tools.fit_function_1st(xdata_1st, *popt_1st)
                
                # Original space R2
                y_mean_1st = np.mean(idt_1st_data_fit)
                ss_res_1st = np.sum((idt_1st_data_fit - y_fit_1st) ** 2)
                ss_tot_1st = np.sum((idt_1st_data_fit - y_mean_1st) ** 2)
                r2_1st = 1 - (ss_res_1st / ss_tot_1st) if ss_tot_1st > 0 else 0
                
                # Logarithmic space R2
                log_r2_1st = self.optimization_tools.calculate_log_r2(
                    idt_1st_data_fit, y_fit_1st, self.fitting['epsilon']
                )
                
                # Output first stage fitting parameters
                print(f"First stage fitting parameters:")
                for i, name in enumerate(['A1', 'b1', 'c1', 'n1', 'E1']):
                    print(f"{name} = {popt_1st[i]}")
                print(f"Original space R2 = {r2_1st}")
                print(f"Logarithmic space R2 = {log_r2_1st}")
            
                # Use first stage fitting results as initial guesses for total
                popt_1st_list = list(popt_1st)
                # Combine first stage results with remaining parameters from initial_guess_total
                initial_guess_total = popt_1st_list + initial_guess_total[5:]
                # Set bounds for first 5 parameters
                # Use parameter variation range from configuration
                variation_range = self.fitting['param_variation_range']
                lower_1st = [p-abs(p*variation_range) for p in popt_1st_list]
                upper_1st = [p+abs(p*variation_range) for p in popt_1st_list]
                lower_rest = self.bounds['lower'][5:]
                upper_rest = self.bounds['upper'][5:]
                bounds_total = (lower_1st + lower_rest, upper_1st + upper_rest)

            # ---- First-stage temperature-rise prefit (1st_Trise_fit) ----
            # Temperature-rise labels only supply initial values and local bounds for the total fit;
            # they do not enter the total IDT objective. Skipped in single-stage mode.
            if self.two_stage and self.config.get('1st_Trise_fit', {}).get('enabled', False):
                temperature_data = self.data_processor.prepare_temperature_data(fuel_df)
                self.optimization_tools.set_temperature_data(temperature_data)
                if temperature_data is not None:
                    coverage = self.optimization_tools.analyze_temperature_coverage(temperature_data)
                    initial_guess_total, self.temperature_prefit_report = (
                        self.optimization_tools.prefit_temperature_parameters(
                            initial_guess_total, bounds_total, fixed_mask_total,
                            coverage['released_parameters']))
                    initial_guess_total = list(initial_guess_total)
                    report = self.temperature_prefit_report
                    if report['status'] == 'completed':
                        bounds_total, self.trise_bound_records = self.optimization_tools.trise_local_bounds(
                            initial_guess_total, bounds_total, coverage['released_parameters'])
                    print(f"Temperature-rise prefit: N={report['N_temperature']}, RMSE "
                          f"{report['initial_temperature_RMSE_K']:.4f} -> {report['temperature_RMSE_K']:.4f} K")

            # Fit total ignition delay time
            print(f"Fitting total ignition delay time...")
            
            # The total stage drops points with IDT_total <= 0 (same as the 1st stage, keeping only nonzero data)
            # Deviation saving still uses the full data so the output row count matches the original CSV
            xdata_full = xdata
            idt_total_data_full = idt_total_data
            mask_total = idt_total_data > 0.0
            xdata = tuple(arr[mask_total] for arr in xdata)
            idt_total_data = idt_total_data[mask_total]

            # Single-stage mode: skip the total-stage fit and assign the 5-parameter result to both the low-T (A1..E1) and high-T (Ah..Eh) parameters,
            # setting k=w=u=s=C0=0 and xf=1 to fully eliminate the influence of these 7 cross-term parameters.
            # Then t_hi = t1, (1 - t1/t_hi) = 0, hence calculate_idt = t1 + t_cf*0 = t1,
            # so the existing result-saving and plotting code can be reused (it requires 17-dimensional parameters).
            if not self.two_stage:
                print("Single stage mode: skip total stage fitting, reuse 1st stage results")
                popt_total = np.array(
                    list(popt_1st) + list(popt_1st) +
                    [initial_guess_total[10], 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
                )
                self.optimization_method_total = "Skipped (single stage mode)"
                # When an alternative result exists: build 17 parameters from the alt 5 parameters with the same rule, for reuse by plotting/saving
                if self.alt_popt_1st is not None:
                    self.alt_popt_total = np.array(
                        list(self.alt_popt_1st) + list(self.alt_popt_1st) +
                        [initial_guess_total[10], 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
                    )
                    self.alt_log_r2_total = self.alt_log_r2_1st
            # Check if we should use both methods
            elif self.genetic_algorithm['use_both_methods_for_total_stage']:
                print("Using both Genetic Algorithm and Least Squares for total stage optimization...")
                print("Optimization order: GA then LS")
                
                # Convert bounds to tuple format for GA
                ga_bounds_total = [(float(bounds_total[0][i]), float(bounds_total[1][i])) for i in range(len(initial_guess_total))]
                # Define the objective function in logarithmic space
                obj_func_log = lambda log_params: self.optimization_tools.objective_function_total_log_space(log_params, xdata, idt_total_data)
                
                # Store optimization method information
                self.optimization_method_total = ""
                
                # First use GA in logarithmic space
                print("Step 1: Running Genetic Algorithm in logarithmic space...")
                ga_result, _, _, _ = self.optimization_tools.genetic_algorithm_optimization_log(
                    obj_func_log, ga_bounds_total, initial_guess=initial_guess_total,
                    population_size=self.genetic_algorithm['population_size'],
                    num_generations=self.genetic_algorithm['num_generations'],
                    mutation_rate=self.genetic_algorithm['mutation_rate'],
                    fixed_mask=fixed_mask_total
                )
                print(f"GA result for total stage: {ga_result}")
                
                # Compute the Logarithmic space R2 of the GA result
                y_fit_ga_total = self.optimization_tools.fit_function_total(xdata, *ga_result)
                log_r2_ga_total = self.optimization_tools.calculate_log_r2(
                    idt_total_data, y_fit_ga_total, self.fitting['epsilon']
                )
                print(f"GA Logarithmic space R2: {log_r2_ga_total}")
                
                # Then use LS in logarithmic space with GA result as initial guess
                print("Step 2: Running Least Squares in logarithmic space with GA result as initial guess...")
                ls_result, ls_fitness = self.optimization_tools.least_squares_optimization_log(
                    xdata, idt_total_data, ga_result, bounds_total, stage='total', fixed_mask=fixed_mask_total
                )
                
                # Compute the Logarithmic space R2 of the LS result
                y_fit_ls_total = self.optimization_tools.fit_function_total(xdata, *ls_result)
                log_r2_ls_total = self.optimization_tools.calculate_log_r2(
                    idt_total_data, y_fit_ls_total, self.fitting['epsilon']
                )
                print(f"Least Squares result for total stage: {ls_result}")
                print(f"Least Squares fitness: {ls_fitness}")
                print(f"Least Squares Logarithmic space R2: {log_r2_ls_total}")
                
                # Compare R2 values and select the better result
                if log_r2_ls_total > log_r2_ga_total:
                    popt_total = ls_result
                    self.optimization_method_total = "Least Squares in logarithmic space (after GA)"
                    print(f"Selected Least Squares result with higher R2: {log_r2_ls_total}")
                else:
                    popt_total = ga_result
                    self.optimization_method_total = "Genetic Algorithm in logarithmic space"
                    # LS lost: keep it as an alternative result, output it and add a second curve in the plots
                    self.alt_popt_total = np.array(ls_result)
                    self.alt_log_r2_total = log_r2_ls_total
                    print(f"Selected GA result with higher R2: {log_r2_ga_total}")
                    print(f"Alternative Least Squares result (Log R2 = {log_r2_ls_total}) kept for comparison")
                
            # Legacy behavior - single method
            elif self.genetic_algorithm['use_ga_for_total_stage']:
                self.optimization_method_total = "Genetic Algorithm in logarithmic space"
                print("Using Genetic Algorithm in logarithmic space for total stage optimization...")
                # Convert bounds to tuple format for GA
                ga_bounds_total = [(float(bounds_total[0][i]), float(bounds_total[1][i])) for i in range(len(initial_guess_total))]
                
                # Define objective function in logarithmic space
                obj_func_log = lambda log_params: self.optimization_tools.objective_function_total_log_space(log_params, xdata, idt_total_data)
                
                # Run genetic algorithm optimization in logarithmic space
                popt_total, best_fitness, params_history, fitness_history = self.optimization_tools.genetic_algorithm_optimization_log(
                    obj_func_log, ga_bounds_total, initial_guess=initial_guess_total,
                    population_size=self.genetic_algorithm['population_size'],
                    num_generations=self.genetic_algorithm['num_generations'],
                    mutation_rate=self.genetic_algorithm['mutation_rate'],
                    fixed_mask=fixed_mask_total
                )

            else:
                self.optimization_method_total = "Least Squares in logarithmic space"
                print("Using Least Squares in logarithmic space for total stage optimization...")
                # Use least_squares_optimization_log to optimize
                popt_total, fitness = self.optimization_tools.least_squares_optimization_log(
                    xdata, idt_total_data, initial_guess_total, bounds_total, stage='total', fixed_mask=fixed_mask_total
                )
            
            # Regularization info comes from the total-stage LS; it matches the final parameters only when that LS result is selected
            # (when GA wins, last_reg_info describes the losing LS solution and must not be written to the result file)
            self.reg_info_selected = self.optimization_method_total.startswith("Least Squares")
            
            # Calculate R2 values for total stage
            y_fit_total = self.optimization_tools.fit_function_total(xdata, *popt_total)
            
            # Original space R2
            y_mean_total = np.mean(idt_total_data)
            ss_res_total = np.sum((idt_total_data - y_fit_total) ** 2)
            ss_tot_total = np.sum((idt_total_data - y_mean_total) ** 2)
            r2_total = 1 - (ss_res_total / ss_tot_total) if ss_tot_total > 0 else 0
            
            # Logarithmic space R2
            log_r2_total = self.optimization_tools.calculate_log_r2(
                idt_total_data, y_fit_total, self.fitting['epsilon']
            )
            
            # Output total stage fitting parameters
            print(f"Total stage fitting parameters:")
            param_names = ['A1', 'b1', 'c1', 'n1', 'E1', 'Ah', 'bh', 'ch', 'nh', 'Eh', 'Teq', 'k', 'w', 'u', 's', 'C0', 'xf']
            for i, name in enumerate(param_names):
                print(f"{name} = {popt_total[i]}")
            print(f"Original space R2 = {r2_total}")
            print(f"Logarithmic space R2 = {log_r2_total}")
            
            # Save fitting parameters to file
            self._save_fit_results(fuel, popt_1st, r2_1st, log_r2_1st, 
                                 popt_total, r2_total, log_r2_total, 
                                 len(idt_1st_data_fit))
            
            # Save fitting data with deviations
            self._save_fitting_data_with_deviations(
                fuel=fuel,
                fuel_df=fuel_df,
                popt_total=popt_total,
                fit_function_total=self.optimization_tools.fit_function_total,
                xdata=xdata_full,
                idt_total_data=idt_total_data_full
            )
            
            # Create and save plots with optimized model parameters
            optimized_model = TwoStageIDTModel(popt_total)
            alt_model = TwoStageIDTModel(self.alt_popt_total) if self.alt_popt_total is not None else None
            self.plotter.create_and_save_plots(
                    fuel=fuel,
                    fuel_df=fuel_df,
                    popt_total=popt_total,
                    log_r2_total=log_r2_total,
                    fit_function_1st=self.optimization_tools.fit_function_1st,
                    fit_function_total=self.optimization_tools.fit_function_total,
                    genetic_algorithm_config=self.genetic_algorithm,
                    fitting_config=self.fitting,
                    data_columns=self.data_processor.columns,
                    model=optimized_model,
                    alt_popt_1st=self.alt_popt_1st,
                    alt_popt_total=self.alt_popt_total,
                    alt_model=alt_model
                )
            
            # Temperature-rise prefit/final-fit comparison CSV (physical rise, no C0 smoothing)
            prefit = self.temperature_prefit_report
            if prefit and prefit.get('status') == 'completed':
                td = self.optimization_tools.temperature_data
                prefit_model = TwoStageIDTModel(np.asarray(initial_guess_total))
                pd.DataFrame({
                    'Pressure/bar': td['xdata'][0], 'Temperature/K': td['xdata'][1],
                    'phi': td['xdata'][2], 'f_molar': td['xdata'][3],
                    'DeltaTcf_data/K': td['target'],
                    'DeltaTcf_prefit/K': prefit_model.calculate_delta_Tcf(*td['xdata']),
                    'DeltaTcf_final/K': optimized_model.calculate_delta_Tcf(*td['xdata']),
                }).to_csv(os.path.join(self.result_dir, f'temperature_prefit_{fuel}.csv'), index=False)
                # Temperature-rise fit plots (same style as the 1st/total IDT plots)
                self.plotter.create_and_save_temperature_plots(
                    fuel=fuel, td=td, prefit_model=prefit_model, final_model=optimized_model)

            print(f"Processing completed for fuel: {fuel}")
            
        except Exception as e:
            print(f"Error processing {fuel}: {str(e)}")
            traceback.print_exc()
    
    def _save_fitting_data_with_deviations(self, fuel, fuel_df, popt_total, fit_function_total, xdata, idt_total_data):
        """Save fitting data with absolute and relative deviations
        
        Args:
            fuel: Fuel name
            fuel_df: Original fuel DataFrame
            popt_total: Optimized parameters
            fit_function_total: Total stage fitting function
            xdata: Input data (p, T, phi, fuel_molar_fraction)
            idt_total_data: Experimental IDT total data
        """
        # Keep only points with IDT_total > 0 (consistent with the fitting/plotting basis; zero values would give meaningless relative deviations)
        mask = idt_total_data > 0.0
        xdata = tuple(np.asarray(arr)[mask] for arr in xdata)
        idt_total_data = np.asarray(idt_total_data)[mask]

        # Calculate fitted IDT values
        idt_total_fit = fit_function_total(xdata, *popt_total)
        
        # Calculate absolute deviations
        absolute_deviations = idt_total_data - idt_total_fit
        
        # Calculate relative deviations (percentage)
        # Avoid division by zero
        epsilon = self.fitting['epsilon']
        relative_deviations = (absolute_deviations / (idt_total_data + epsilon)) * 100
        
        # Create a copy of the original DataFrame (also dropping zero-value rows to keep the row order consistent)
        result_df = fuel_df[mask].copy()
        
        # Drop empty columns caused by extra trailing commas in the source CSV (pandas auto-names them Unnamed: N)
        result_df = result_df.drop(columns=[c for c in result_df.columns if str(c).startswith('Unnamed')])
        
        # Add IDT_1st / IDT_total columns computed with the optimized correlation (placed before the deviation columns)
        optimized_model = TwoStageIDTModel(popt_total)
        result_df['IDT_1st_fit/ms'] = optimized_model.calculate_idt_1st(*xdata)
        result_df['IDT_total_fit/ms'] = idt_total_fit
        # Physical temperature rise after the final fit (no C0 smoothing), consistent with the prefit basis
        result_df['DeltaTcf_fit/K'] = optimized_model.calculate_delta_Tcf(*xdata)
        temp_data = self.optimization_tools.temperature_data
        result_df['temperature_used_in_prefit'] = (
            np.asarray(temp_data['mask'])[mask] if temp_data is not None else False)
        
        # Add absolute and relative deviation columns
        result_df['Absolute_Deviation'] = absolute_deviations
        result_df['Relative_Deviation(%)'] = relative_deviations
        
        # Generate output filename with _pre suffix
        # Extract original filename without extension
        original_filename = os.path.basename(self.data_processor.data_file)
        base_name = os.path.splitext(original_filename)[0]
        
        # Create output filename: {base_name}_pre.csv
        output_filename = f"{base_name}_pre.csv"
        output_path = os.path.join(self.result_dir, output_filename)
        
        # Save to CSV
        result_df.to_csv(output_path, index=False)
        
        print(f"Fitting data with deviations saved to {output_path}")
        print(f"  Absolute deviation: min={np.min(absolute_deviations):.6f}, max={np.max(absolute_deviations):.6f}, mean={np.mean(absolute_deviations):.6f}")
        print(f"  Relative deviation: min={np.min(relative_deviations):.2f}%, max={np.max(relative_deviations):.2f}%, mean={np.mean(relative_deviations):.2f}%")
    
    def _save_fit_results(self, fuel, popt_1st, r2_1st, log_r2_1st, popt_total, r2_total, log_r2_total, idt_1st_data_count):
        """Save fitting results to file"""
        # Use current directory for results
        file_name = os.path.join(self.result_dir, f'fit_results_{fuel}.txt')
        
        # Check if parameters are near bounds
        param_names = ['A1', 'b1', 'c1', 'n1', 'E1', 'Ah', 'bh', 'ch', 'nh', 'Eh', 'Teq', 'k', 'w', 'u', 's', 'C0', 'xf']
        warnings = []
        
        # Check each parameter
        for i, param_value in enumerate(popt_total):
            # In single-stage mode, indices 10-16 (Teq/k/w/u/s/C0/xf) are constructed values rather than fitted results; skip the bound check
            if not self.two_stage and i >= 10:
                continue
            param_name = param_names[i]
            lower_bound = float(self.bounds['lower'][i])
            upper_bound = float(self.bounds['upper'][i])
            
            # Calculate 1% of the bound range
            tolerance_up = abs(upper_bound * 0.01) if upper_bound != 0 else 1e-2  # Avoid division by zero
            tolerance_lowr = abs(lower_bound * 0.01) if lower_bound != 0 else 1e-2  # Avoid division by zero
            
            # Check if near lower bound
            if param_value - lower_bound <= tolerance_lowr:
                warnings.append(f"WARNING: {param_name} near lower bound limit ({lower_bound})")
            # Check if near upper bound
            elif upper_bound - param_value <= tolerance_up:
                warnings.append(f"WARNING: {param_name} near upper bound limit ({upper_bound})")
        
        with open(file_name, 'w') as f:
            f.write(f"Fuel: {fuel}\n")
            f.write("Optimization objective: Logarithmic space absolute deviation squared sum\n")
            
            # Add optimization method information
            f.write(f"First stage optimization method: {self.optimization_method_1st}\n")
            f.write(f"Total stage optimization method: {self.optimization_method_total}\n\n")
            
            # xf regularization self-calibration info (present only in two-stage mode when the regularization path was triggered and the LS result was selected)
            reg_info = self.optimization_tools.last_reg_info
            if reg_info is not None and self.reg_info_selected:
                f.write("xf regularization (soft anchoring, IRLS-decoupled):\n")
                f.write("  source = total-stage Least Squares result (selected)\n")
                f.write(f"  target = {reg_info['target']}\n")
                f.write(f"  tolerance (delta = (upper-lower)/2) = {reg_info['delta']}\n")
                f.write(f"  final weight (lambda) = {reg_info['lam_final']:.6g}\n")
                f.write(f"  xf baseline (lambda=0) = {reg_info['xf_baseline']:.6f}\n")
                f.write(f"  xf fitted value = {reg_info['xf_value']:.6f}\n")
                f.write(f"  xf deviation = {reg_info['deviation']:.6f}\n")
                f.write(f"  Log-R2 baseline = {reg_info['log_r2_baseline']}\n")
                f.write(f"  Log-R2 with regularization = {reg_info['log_r2_final']}\n")
                f.write(f"  Log-R2 drop = {reg_info['r2_drop']:.3e} "
                        f"(budget = {reg_info['r2_budget']:.3e})\n")
                f.write(f"  IRLS iterations = {reg_info['irls_iters']}\n\n")
            
            f.write("First stage fitting parameters:\n")
            f.write(f"A1 = {popt_1st[0]}\n")
            f.write(f"b1 = {popt_1st[1]}\n")
            f.write(f"c1 = {popt_1st[2]}\n")
            f.write(f"n1 = {popt_1st[3]}\n")
            f.write(f"E1 = {popt_1st[4]}\n")
            # Only two-stage mode uses min_data_points to judge whether the data is sufficient
            if self.two_stage and idt_1st_data_count < self.fitting['min_data_points']:
                f.write("Note: Insufficient data points for first stage fitting, using default parameters\n")
            f.write(f"Original space R2 = {r2_1st}\n")
            f.write(f"Logarithmic space R2 = {log_r2_1st}\n\n")
            
            prefit = getattr(self, 'temperature_prefit_report', None)
            if prefit and prefit.get('status') in ('completed', 'all_fixed'):
                f.write("1st-stage temperature-rise prefit: equal-weight least squares in K (physical rise, no C0 smoothing).\n")
                f.write(f"Temperature labels = {prefit['N_temperature']}\n")
                f.write(f"Temperature prefit RMSE = {prefit['initial_temperature_RMSE_K']:.9g} -> {prefit['temperature_RMSE_K']:.9g} K\n")
                for name, value in prefit['parameters'].items():
                    f.write(f"Prefit {name} = {value}\n")
                if prefit['released_parameters']:
                    f.write(f"Released to original bounds (insufficient coverage): {prefit['released_parameters']}\n")
                f.write("\n")

            f.write("Total ignition delay time fitting parameters:\n")
            for i, name in enumerate(param_names):
                f.write(f"{name} = {popt_total[i]}\n")            
            
            f.write(f"Original space R2 = {r2_total}\n")
            f.write(f"Logarithmic space R2 = {log_r2_total}\n")

            # Alternative result: when the LS Log-R2 loses (GA selected), the LS result is saved as well for comparison
            if self.alt_popt_1st is not None or self.alt_popt_total is not None:
                f.write("\nAlternative result (Least Squares, lower Log-R2, kept for comparison):\n")
                if self.alt_popt_1st is not None:
                    f.write("Alternative first stage fitting parameters:\n")
                    for name, value in zip(param_names[:5], self.alt_popt_1st):
                        f.write(f"{name} = {value}\n")
                    f.write(f"Alternative Logarithmic space R2 = {self.alt_log_r2_1st}\n")
                if self.alt_popt_total is not None:
                    f.write("Alternative total ignition delay time fitting parameters:\n")
                    for name, value in zip(param_names, self.alt_popt_total):
                        f.write(f"{name} = {value}\n")
                    f.write(f"Alternative total Logarithmic space R2 = {self.alt_log_r2_total}\n")

            # Write warnings if any
            if warnings:
                f.write("\nWARNINGS:\n")
                for warning in warnings:
                    f.write(f"{warning}\n")
        
        print(f"Fitting parameters saved to {file_name}")
        
        # Also print warnings to console if any
        if warnings:
            print("\nWARNINGS detected in fitting parameters:")
            for warning in warnings:
                print(warning)     
    
    def process_all_fuels(self):
        """Process all unique fuels in the dataset"""
        # Get unique fuels from the data
        fuels = self.data_processor.df[self.data_processor.columns['fuel']].unique()
        
        print(f"Found {len(fuels)} fuels to process")
        
        # Process each fuel
        for fuel in fuels:
            self.process_fuel(fuel)

# Main execution function
def main():
    """Main function to run the IDT fitter"""
    # Initialize the fitter
    fitter = IDTFitter()
    
    # Process all fuels
    fitter.process_all_fuels()

if __name__ == "__main__":
    main()