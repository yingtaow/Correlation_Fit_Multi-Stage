import matplotlib.pyplot as plt
import numpy as np
import os

class IDTPlotter:
    """
    Plotter class for generating ignition delay time (IDT) related plots.
    This class handles all visualization aspects of the IDT fitting process.
    """
    def __init__(self, result_dir=None, plotting_params=None):
        """Initialize the plotter with configuration parameters
        
        Args:
            result_dir: Directory where plots will be saved
            plotting_params: Dictionary containing plotting configuration
        """
        # Set result directory
        self.result_dir = result_dir or os.path.dirname(os.path.abspath(__file__))
        os.makedirs(self.result_dir, exist_ok=True)
        
        # Default plotting parameters
        default_params = {
            'figure_size': (16.0, 12.0),
            'dpi': 300,
            'axis_labels': {
                'inv_temp': "1000 / T",
                'first_stage_idt': "1st Stage IDT / ms",
                'total_idt': "Total IDT / ms",
                'original_first_stage': "Original 1st Stage IDT / ms",
                'fitted_first_stage': "Fitted 1st Stage IDT / ms",
                'original_total': "Original Total IDT / ms",
                'fitted_total': "Fitted Total IDT / ms"
            },
            'legend_labels': {
                'data_points': "Data points",
                'fitted_curve': "Fitted curve",
                'ideal_fit': "Ideal fit (y=x)",
                'no_data': "No data available"
            }
        }
        
        # Merge provided parameters with defaults
        self.plotting = {**default_params, **(plotting_params or {})}
    
    def create_and_save_plots(self, fuel, fuel_df, popt_total, log_r2_total, 
                             fit_function_1st, fit_function_total, 
                             genetic_algorithm_config, fitting_config, 
                             data_columns, model):
        """Create and save complete 2x2 plot set for IDT fitting results
        
        Args:
            fuel: Fuel name
            fuel_df: DataFrame containing fuel data
            popt_total: Total stage fitted parameters
            log_r2_total: Total stage logarithmic R² value
            fit_function_1st: First stage fitting function
            fit_function_total: Total stage fitting function
            genetic_algorithm_config: Genetic algorithm configuration
            fitting_config: Fitting configuration
            data_columns: Data column names from configuration
            model: TwoStageIDTModel instance
        """
        # Use first 5 parameters from popt_total as first stage parameters
        popt_1st = popt_total[:5]
        # Create figure
        fig, axes = plt.subplots(2, 2, figsize=tuple(self.plotting['figure_size']))
        
        # Sort data by temperature
        df_sorted = fuel_df.sort_values(by=data_columns['temperature'])
        
        # Reapply mask for sorted data
        idt_1st_processed = np.where(
            (df_sorted[data_columns['idt_first_stage']] > 2 * fitting_config['first_stage_threshold']) & 
            (df_sorted[data_columns['idt_first_stage']] < (df_sorted[data_columns['idt_total']] - 0.5 * fitting_config['first_stage_threshold'])), 
            df_sorted[data_columns['idt_first_stage']], 0.0
        )
        mask_1st_sorted = idt_1st_processed > 0
        df_sorted_filtered_1st = df_sorted[mask_1st_sorted].copy()
        
        # Calculate median values for normalization
        median_phi = np.median(fuel_df[data_columns['phi']])
        median_fuel_molar_fraction = np.median(fuel_df[data_columns['fuel_molar_fraction']])
        median_pressure = np.median(fuel_df[data_columns['pressure']])
        
        # First stage IDT inverse temperature plot
        # Since we don't have log_r2_1st anymore, we'll calculate a dummy value or use None
        self._plot_first_stage(axes[0, 0], fuel, df_sorted_filtered_1st, popt_1st,
                              median_phi, median_fuel_molar_fraction, median_pressure,
                              fit_function_1st, genetic_algorithm_config, data_columns)
        # Prepare data for total ignition delay time plot
        x_plot_total_all = 1000 / df_sorted[data_columns['temperature']]
        # Total ignition delay time inverse temperature plot
        self._plot_total_idt(axes[0, 1], fuel, df_sorted, log_r2_total, x_plot_total_all, median_phi, 
                            median_fuel_molar_fraction, median_pressure, genetic_algorithm_config, data_columns, model)
        
        # First stage IDT scatter plot
        self._plot_first_stage_scatter(axes[1, 0], fuel, df_sorted_filtered_1st, popt_1st,
                                     fit_function_1st, genetic_algorithm_config, data_columns)
        
        # Total ignition delay time scatter plot
        self._plot_total_idt_scatter(axes[1, 1], fuel, df_sorted, popt_total,
                                    fit_function_total, genetic_algorithm_config, data_columns)
        
        # Adjust layout and save
        plt.tight_layout()
        img_name = os.path.join(self.result_dir, f'fit_plot_{fuel}.png')
        plt.savefig(img_name, dpi=self.plotting['dpi'], bbox_inches='tight')
        print(f'Fitting plot saved to {img_name}')
        
        # Close figure to free memory
        plt.close(fig)
        
        # Generate IDT model plot
        # Use the same temperature range as the plotting data
        temperature_data = df_sorted[data_columns['temperature']]
        temperature_range = np.linspace(min(temperature_data), max(temperature_data), 100)
        
        # Call the IDT model plotting method
        self.plot_idt_curves(fuel, model, median_pressure, temperature_range, median_phi, median_fuel_molar_fraction)
    
    def _plot_first_stage(self, ax, fuel, df_sorted_filtered_1st, popt_1st,
                          median_phi, median_fuel_molar_fraction, median_pressure,
                          fit_function_1st, genetic_algorithm_config, data_columns):
        """Plot first stage IDT vs 1000/T
        
        Args:
            ax: Matplotlib axis object
            fuel: Fuel name
            df_sorted_filtered_1st: Filtered and sorted DataFrame for first stage
            popt_1st: First stage fitted parameters
            log_r2_1st: First stage logarithmic R² value
            median_phi: Median equivalence ratio
            median_fuel_molar_fraction: Median fuel molar fraction
            median_pressure: Median pressure
            fit_function_1st: First stage fitting function
            genetic_algorithm_config: Genetic algorithm configuration
            data_columns: Data column names
        """
        if not df_sorted_filtered_1st.empty:
            x_plot_1st = 1000 / df_sorted_filtered_1st[data_columns['temperature']]
            
            # Calculate scaling factor using median values
            phi_scaling = (df_sorted_filtered_1st[data_columns['phi']] / median_phi) ** popt_1st[1]
            fuel_scaling = (df_sorted_filtered_1st[data_columns['fuel_molar_fraction']] / median_fuel_molar_fraction) ** popt_1st[2]
            pressure_scaling = (df_sorted_filtered_1st[data_columns['pressure']] / median_pressure) ** popt_1st[3]
            
            # Normalize IDT values using median-based scaling factors
            y_plot_1st = df_sorted_filtered_1st[data_columns['idt_first_stage']] / (
                phi_scaling * fuel_scaling * pressure_scaling)
            
            ax.plot(x_plot_1st, y_plot_1st, 'o', label=self.plotting['legend_labels']['data_points'])
            
            p_plot_1st = df_sorted_filtered_1st[data_columns['pressure']].values
            T_plot_1st = df_sorted_filtered_1st[data_columns['temperature']].values
            phi_plot_1st = df_sorted_filtered_1st[data_columns['phi']].values
            f_molar_plot_1st = df_sorted_filtered_1st[data_columns['fuel_molar_fraction']].values
            x_pred_1st = (p_plot_1st, T_plot_1st, phi_plot_1st, f_molar_plot_1st)
            
            # Apply the same normalization to predicted values
            y_pred_1st = fit_function_1st(x_pred_1st, *popt_1st) / (
                phi_scaling * fuel_scaling * pressure_scaling)            
            
            if (y_plot_1st > 0).all() and (y_pred_1st > 0).all():
                ax.set_yscale('log')
                scale_type_1st = 'Logarithmic'
            else:
                ax.set_yscale('linear')
                scale_type_1st = 'Linear'
                
            ax.plot(x_plot_1st, y_pred_1st, 'r-', label=self.plotting['legend_labels']['fitted_curve'])
            
            # Add optimization method to the plot title
            optimization_method = "GA" if genetic_algorithm_config['use_ga_for_1st_stage'] else "LS"
            
            # Add normalization parameters to the plot title
            # Since log_r2_1st is not available, we'll remove it from the title
            ax.set_title(f'{fuel} First Stage Fit ({scale_type_1st}, {optimization_method})\n' \
                         f'Normalized: φ={median_phi:.3f}, f={median_fuel_molar_fraction:.3f}, P={median_pressure:.1f} bar')
        else:
            ax.set_yscale('linear')
            ax.plot([], [], 'o', label=self.plotting['legend_labels']['data_points'])
            ax.set_title(f'{fuel} First Stage Fit (No Data)')
            
        ax.set_xlabel(self.plotting['axis_labels']['inv_temp'])
        ax.set_ylabel(self.plotting['axis_labels']['first_stage_idt'])
        ax.legend()
    
    def _plot_total_idt(self, ax, fuel, df_sorted, log_r2_total, x_plot_total_all, median_phi, 
                        median_fuel_molar_fraction, median_pressure, genetic_algorithm_config, data_columns, model):
        """Plot total IDT vs 1000/T
        
        Args:
            ax: Matplotlib axis object
            fuel: Fuel name
            df_sorted: Sorted DataFrame
            idt_1st_processed: Processed first stage IDT data
            popt_total: Total stage fitted parameters
            log_r2_total: Total stage logarithmic R² value
            x_plot_total_all: x-axis values (1000/T) for all data
            median_phi: Median equivalence ratio
            median_fuel_molar_fraction: Median fuel molar fraction
            median_pressure: Median pressure
            fit_function_1st: First stage fitting function
            fit_function_total: Total stage fitting function
            genetic_algorithm_config: Genetic algorithm configuration
            data_columns: Data column names
            model: TwoStageIDTModel instance
        """
        p_plot_all = df_sorted[data_columns['pressure']].values
        T_plot_all = df_sorted[data_columns['temperature']].values
        phi_plot_all = df_sorted[data_columns['phi']].values
        f_molar_plot_all = df_sorted[data_columns['fuel_molar_fraction']].values
        x_pred_all = (p_plot_all, T_plot_all, phi_plot_all, f_molar_plot_all)
        
        # Create an array with the same shape as p_plot_all, filled with median_pressure
        median_pressure_array = np.full_like(p_plot_all, median_pressure)
        median_phi_array = np.full_like(phi_plot_all, median_phi)
        median_fuel_array = np.full_like(f_molar_plot_all, median_fuel_molar_fraction)
        x_pred_all_cf = (median_pressure_array, T_plot_all, median_phi_array, median_fuel_array)

        # Calculate predicted total IDT and normalized total IDT
        IDT_total = model.calculate_idt(*x_pred_all)
        IDT_total_scaled = model.calculate_idt(*x_pred_all_cf)      

        # Calculate total IDT 
        y_plot_total = (df_sorted[data_columns['idt_total']]) / IDT_total * IDT_total_scaled        
        ax.plot(x_plot_total_all, y_plot_total, 'o', label=self.plotting['legend_labels']['data_points'])

        y_pred_total = model.calculate_idt(*x_pred_all_cf)
        
        # Add optimization method to the plot title
        optimization_method = "GA" if genetic_algorithm_config['use_ga_for_total_stage'] else "LS"
        
        # Plot individual components for debugging
        # ax.plot(x_plot_total_all, y_pred_1st, 'g--', label='First Stage (y_pred_1st)')
        # ax.plot(x_plot_total_all, y_pred_cf, 'b--', label='Cross Term (y_pred_cf)')
        # ax.plot(x_plot_total_all, y_pred_hi, 'm--', label='High Temp (y_pred_hi)')
        
        # Plot total fitted curve
        ax.plot(x_plot_total_all, y_pred_total, 'r-', label=self.plotting['legend_labels']['fitted_curve'])
        
        ax.set_yscale('log')
        ax.set_xlabel(self.plotting['axis_labels']['inv_temp'])
        ax.set_ylabel(self.plotting['axis_labels']['total_idt'])
        
        # Add normalization parameters to the plot title
        ax.set_title(f'{fuel} Total IDT Fit (Log R2 = {log_r2_total:.3f}, {optimization_method})\n' \
                     f'Normalized: φ={median_phi:.3f}, f={median_fuel_molar_fraction:.3f}, P={median_pressure:.1f} bar')
        ax.legend()
    
    def _plot_first_stage_scatter(self, ax, fuel, df_sorted_filtered_1st, popt_1st,
                                 fit_function_1st, genetic_algorithm_config, data_columns):
        """Plot first stage IDT scatter plot (original vs fitted)
        
        Args:
            ax: Matplotlib axis object
            fuel: Fuel name
            df_sorted_filtered_1st: Filtered and sorted DataFrame for first stage
            popt_1st: First stage fitted parameters
            fit_function_1st: First stage fitting function
            genetic_algorithm_config: Genetic algorithm configuration
            data_columns: Data column names
        """
        if not df_sorted_filtered_1st.empty:
            p_scatter_1st = df_sorted_filtered_1st[data_columns['pressure']].values
            T_scatter_1st = df_sorted_filtered_1st[data_columns['temperature']].values
            phi_scatter_1st = df_sorted_filtered_1st[data_columns['phi']].values
            f_molar_scatter_1st = df_sorted_filtered_1st[data_columns['fuel_molar_fraction']].values
            x_pred_scatter_1st = (p_scatter_1st, T_scatter_1st, phi_scatter_1st, f_molar_scatter_1st)
            y_fit_1st_scatter = fit_function_1st(x_pred_scatter_1st, *popt_1st)
            
            has_positive_idt_1st = (df_sorted_filtered_1st[data_columns['idt_first_stage']] > 0).all()
            has_positive_fit_1st = (y_fit_1st_scatter > 0).all()
            use_log_scale_1st = has_positive_idt_1st and has_positive_fit_1st
            
            valid_idt_1st = df_sorted_filtered_1st[data_columns['idt_first_stage']]
            valid_fit_1st = y_fit_1st_scatter
            
            if use_log_scale_1st:
                min_val_1st = min(min(valid_idt_1st), min(valid_fit_1st))
                max_val_1st = max(max(valid_idt_1st), max(valid_fit_1st))
            else:
                min_val_1st = max(min(min(valid_idt_1st), min(valid_fit_1st)), 0)
                max_val_1st = max(max(valid_idt_1st), max(valid_fit_1st))
            
            plot_min_1st = max(min_val_1st*0.95, 1e-3)
            plot_max_1st = max_val_1st*1.05
                       
            if use_log_scale_1st:
                ax.set_xscale('log')
                ax.set_yscale('log')
            else:
                ax.set_xscale('linear')
                ax.set_yscale('linear')
                if min_val_1st <= 0:
                    plot_min_1st = 0
            
            # Ensure valid limits before setting
            if plot_max_1st > plot_min_1st:
                ax.scatter(valid_idt_1st, valid_fit_1st, alpha=0.6, label=self.plotting['legend_labels']['data_points'])
                ax.plot([plot_min_1st, plot_max_1st], [plot_min_1st, plot_max_1st], 'r--', label=self.plotting['legend_labels']['ideal_fit'])
                ax.set_xlim(plot_min_1st, plot_max_1st)
                ax.set_ylim(plot_min_1st, plot_max_1st)
            
            scale_type_1st = 'Log-Log' if use_log_scale_1st else 'Linear'
            optimization_method = "GA" if genetic_algorithm_config['use_ga_for_1st_stage'] else "LS"
            ax.set_title(f'{fuel}: Original vs Fitted 1st Stage IDT ({scale_type_1st}, {optimization_method})')
            ax.legend()
        else:
            ax.set_xscale('linear')
            ax.set_yscale('linear')
            ax.set_title(f'{fuel}: Original vs Fitted 1st Stage IDT (No Data)')
            ax.plot([], [], 'o', label=self.plotting['legend_labels']['no_data'])
            ax.legend()
        
        ax.set_xlabel(self.plotting['axis_labels']['original_first_stage'])
        ax.set_ylabel(self.plotting['axis_labels']['fitted_first_stage'])
        ax.set_aspect('equal', adjustable='box')
    
    def _plot_total_idt_scatter(self, ax, fuel, df_sorted, popt_total,
                               fit_function_total, genetic_algorithm_config, data_columns):
        """Plot total IDT scatter plot (original vs fitted)
        
        Args:
            ax: Matplotlib axis object
            fuel: Fuel name
            df_sorted: Sorted DataFrame
            popt_total: Total stage fitted parameters
            fit_function_total: Total stage fitting function
            genetic_algorithm_config: Genetic algorithm configuration
            data_columns: Data column names
        """
        p_plot_all = df_sorted[data_columns['pressure']].values
        T_plot_all = df_sorted[data_columns['temperature']].values
        phi_plot_all = df_sorted[data_columns['phi']].values
        f_molar_plot_all = df_sorted[data_columns['fuel_molar_fraction']].values
        x_pred_all = (p_plot_all, T_plot_all, phi_plot_all, f_molar_plot_all)
        
        y_fit_total_all = fit_function_total(x_pred_all, *popt_total)
        
        min_val_total = min(min(df_sorted[data_columns['idt_total']]), min(y_fit_total_all))
        max_val_total = max(max(df_sorted[data_columns['idt_total']]), max(y_fit_total_all))
        plot_min_total = max(min_val_total*0.95, 1e-3)
        plot_max_total = max_val_total * 1.05
        
        ax.set_xscale('log')
        ax.set_yscale('log')
        # Ensure valid limits before setting
        if plot_max_total > plot_min_total:
            ax.scatter(df_sorted[data_columns['idt_total']], y_fit_total_all, alpha=0.6, label=self.plotting['legend_labels']['data_points'])
            ax.plot([plot_min_total, plot_max_total], [plot_min_total, plot_max_total], 'r--', label=self.plotting['legend_labels']['ideal_fit'])
            ax.set_xlim(plot_min_total, plot_max_total)
            ax.set_ylim(plot_min_total, plot_max_total)
        ax.set_xlabel(self.plotting['axis_labels']['original_total'])
        ax.set_ylabel(self.plotting['axis_labels']['fitted_total'])
        
        # Add optimization method to the plot title
        optimization_method = "GA" if genetic_algorithm_config['use_ga_for_total_stage'] else "LS"
        ax.set_title(f'{fuel}: Original vs Fitted Total IDT ({optimization_method})')
        ax.legend()
        ax.set_aspect('equal', adjustable='box')
    
    def plot_idt_curves(self, fuel, model, pressure, temperature_range, phi, f_molar):
        """Plot IDT curves (idt_1st, idt_hi, idt_cf, idt_total) vs 1000/T
        
        Args:
            fuel: Fuel name
            model: TwoStageIDTModel instance
            pressure: Pressure in bar
            temperature_range: Temperature range in Kelvin
            phi: Equivalence ratio
            f_molar: Fuel molar fraction
        """
        T = temperature_range
        inv_T = 1000 / T  # 1000/T, x-axis
        
        # Calculate various IDT components
        idt_1st = model.calculate_idt_1st(pressure, T, phi, f_molar)
        idt_hi = model.calculate_idt_hi(pressure, T, phi, f_molar)
        idt_cf = model.calculate_idt_cf(pressure, T, phi, f_molar)
        idt_total = model.calculate_idt(pressure, T, phi, f_molar)
        
        # Convert IDT to milliseconds
        idt_1st_ms = idt_1st * 1000
        idt_hi_ms = idt_hi * 1000
        idt_cf_ms = idt_cf * 1000
        idt_total_ms = idt_total * 1000
        
        # Create figure
        plt.figure(figsize=(10, 6))
        
        # Plot curves
        plt.plot(inv_T, idt_1st_ms, label='IDT_1st', color='blue', linestyle='-.', linewidth=2)
        plt.plot(inv_T, idt_hi_ms, label='IDT_hi', color='green', linestyle='--', linewidth=2)
        plt.plot(inv_T, idt_cf_ms, label='IDT_cf', color='orange', linestyle=':', linewidth=2)
        plt.plot(inv_T, idt_total_ms, label='IDT_total', color='red', linestyle='-', linewidth=2)
        
        # Set axes
        plt.xlabel('1000/T (K⁻¹)', fontsize=14)
        plt.ylabel('IDT (ms)', fontsize=14)
        plt.yscale('log')
        
        # Set title
        plt.title(f'Ignition Delay Time Model (p={pressure} bar, φ={phi})', fontsize=16)
        
        # Add legend and grid
        plt.legend(fontsize=12, loc='best')
        plt.grid(True, which='both', linestyle='--', alpha=0.7)
        
        # Save figure
        save_path = os.path.join(self.result_dir, f'fit_results_{fuel}_model.png')
        plt.tight_layout()
        plt.savefig(save_path, dpi=300)
        plt.close()
        
        print(f"IDT model plot saved to: {save_path}")