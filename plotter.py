import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import os

# Publication-grade global plotting parameters (Times New Roman font, inward ticks, ticks on all four sides, etc.)
_PUBLICATION_RC_PARAMS = {
    'font.family': 'serif',
    'font.serif': ['Times New Roman', 'Times', 'DejaVu Serif'],
    # Use the STIX font for math text (e.g. 10^2 superscripts on log scales), matching the Times New Roman style
    'mathtext.fontset': 'stix',
    'font.size': 10,
    'axes.labelsize': 11,
    'axes.titlesize': 11,
    'legend.fontsize': 9,
    # Tick label font size (adjust up or down as needed)
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'xtick.direction': 'in',
    'ytick.direction': 'in',
    'xtick.top': True,
    'ytick.right': True,
    'axes.linewidth': 1.0,
    'lines.linewidth': 1.5,
    # Marker size: default 6, reduced by 2 to 4 as required (adjustable, e.g. 3/5/6; both the
    # ax.plot marker size and the default ax.scatter point area are controlled by this parameter)
    'lines.markersize': 4,
    'savefig.dpi': 600,
    'figure.dpi': 100,
    # Legend without a frame
    'legend.frameon': False,
}
mpl.rcParams.update(_PUBLICATION_RC_PARAMS)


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
            'dpi': 600,
            # Single publication figure size (inches): 140x105 mm (about 1.5 column widths)
            'panel_figure_size': (5.51, 4.13),
            # Parity plots (equal aspect) use a square: 115x115 mm
            'scatter_figure_size': (4.53, 4.53),
            'panel_dpi': 600,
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
                'data_points': "Normalized Data",
                'fitted_curve': "Correlation curve",
                'alt_fitted_curve': "Alternative fit (LS)",
                'ideal_fit': "Ideal fit (y=x)",
                'no_data': "No data available"
            }
        }
        
        # Merge provided parameters with defaults
        self.plotting = {**default_params, **(plotting_params or {})}
    
    @staticmethod
    def _optimization_method_label(genetic_algorithm_config, stage):
        """Return the optimization method label shown in plot titles
        
        Args:
            genetic_algorithm_config: Genetic algorithm configuration
            stage: '1st' or 'total'
        """
        if genetic_algorithm_config.get(f'use_both_methods_for_{stage}_stage'):
            return "GA+LS"
        return "GA" if genetic_algorithm_config.get(f'use_ga_for_{stage}_stage') else "LS"
    
    def create_and_save_plots(self, fuel, fuel_df, popt_total, log_r2_total, 
                             fit_function_1st, fit_function_total, 
                             genetic_algorithm_config, fitting_config, 
                             data_columns, model,
                             alt_popt_1st=None, alt_popt_total=None, alt_model=None):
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
            alt_popt_1st: Alternative first stage parameters (optional)
            alt_popt_total: Alternative total stage parameters (optional)
            alt_model: Alternative TwoStageIDTModel instance (optional)
        """
        # Use first 5 parameters from popt_total as first stage parameters
        popt_1st = popt_total[:5]
        
        # Sort data by temperature
        df_sorted = fuel_df.sort_values(by=data_columns['temperature'])
        
        # Single-stage mode: the first-stage plot uses the IDT_total column data (consistent with the fitting target)
        two_stage = fitting_config.get('two_stage', True)
        plot_data_columns = data_columns
        if not two_stage:
            plot_data_columns = dict(data_columns)
            plot_data_columns['idt_first_stage'] = data_columns['idt_total']
        
        # Plotting keeps only points with nonzero target values (zeros cannot display on log axes; consistent with the fitting basis)
        df_sorted_filtered_1st = df_sorted.dropna(subset=[plot_data_columns['idt_first_stage']]).copy()
        df_sorted_filtered_1st = df_sorted_filtered_1st[
            df_sorted_filtered_1st[plot_data_columns['idt_first_stage']] > 0].copy()
        # Two-stage mode: when IDT_1st is nearly equal to IDT_total the point is actually a total IDT and is excluded from the 1st-stage plot
        if two_stage:
            threshold_1st = float(fitting_config.get('first_stage_threshold', 1.0))
            diff_1st_total = (
                df_sorted_filtered_1st[plot_data_columns['idt_first_stage']]
                - df_sorted_filtered_1st[data_columns['idt_total']]).abs()
            df_sorted_filtered_1st = df_sorted_filtered_1st[
                diff_1st_total >= threshold_1st / 4.0].copy()
        
        # Calculate median values for normalization
        median_phi = np.median(fuel_df[data_columns['phi']])
        median_fuel_molar_fraction = np.median(fuel_df[data_columns['fuel_molar_fraction']])
        median_pressure = np.median(fuel_df[data_columns['pressure']])
        
        # Prepare data for total ignition delay time plot
        # Likewise keep only points with IDT_total > 0
        df_sorted_filtered_total = df_sorted.dropna(subset=[data_columns['idt_total']]).copy()
        df_sorted_filtered_total = df_sorted_filtered_total[
            df_sorted_filtered_total[data_columns['idt_total']] > 0].copy()
        x_plot_total_all = 1000 / df_sorted_filtered_total[data_columns['temperature']]
        
        # ---- Output four separate publication-grade figures (600 DPI PNG each) ----
        # Figure (a): first-stage IDT vs 1000/T
        fig_a, ax_a = plt.subplots(figsize=tuple(self.plotting['panel_figure_size']))
        self._plot_first_stage(ax_a, fuel, df_sorted_filtered_1st, popt_1st,
                               median_phi, median_fuel_molar_fraction, median_pressure,
                               fit_function_1st, genetic_algorithm_config, plot_data_columns,
                               alt_popt_1st)
        self._finalize_and_save_panel(fig_a, fuel, '1st_stage')
        
        # Figure (b): total IDT vs 1000/T
        fig_b, ax_b = plt.subplots(figsize=tuple(self.plotting['panel_figure_size']))
        self._plot_total_idt(ax_b, fuel, df_sorted_filtered_total, log_r2_total, x_plot_total_all, median_phi,
                             median_fuel_molar_fraction, median_pressure, genetic_algorithm_config,
                             data_columns, model, alt_model)
        self._finalize_and_save_panel(fig_b, fuel, 'total_idt')
        
        # Figure (c): first-stage parity plot (original vs fitted)
        fig_c, ax_c = plt.subplots(figsize=tuple(self.plotting['scatter_figure_size']))
        self._plot_first_stage_scatter(ax_c, fuel, df_sorted_filtered_1st, popt_1st,
                                       fit_function_1st, genetic_algorithm_config, plot_data_columns,
                                       alt_popt_1st)
        self._finalize_and_save_panel(fig_c, fuel, '1st_scatter')
        
        # Figure (d): total IDT parity plot (original vs fitted)
        fig_d, ax_d = plt.subplots(figsize=tuple(self.plotting['scatter_figure_size']))
        self._plot_total_idt_scatter(ax_d, fuel, df_sorted_filtered_total, popt_total,
                                     fit_function_total, genetic_algorithm_config, data_columns,
                                     alt_popt_total)
        self._finalize_and_save_panel(fig_d, fuel, 'total_scatter')
        
        # Generate IDT model plot
        # Use the same temperature range as the plotting data
        temperature_data = df_sorted[data_columns['temperature']]
        temperature_range = np.linspace(min(temperature_data), max(temperature_data), 100)
        
        # Call the IDT model plotting method
        self.plot_idt_curves(fuel, model, median_pressure, temperature_range, median_phi, median_fuel_molar_fraction,
                             alt_model=alt_model)

    def create_and_save_temperature_plots(self, fuel, td, prefit_model, final_model):
        """Two temperature-rise fit plots (called only when the temperature-rise prefit completes)

        Figure (e): normalized temperature (linear scale) vs temperature rise -- each
        condition is shifted to the reference condition (P/phi/f medians) by the drift
        theta = Teq*P^k*phi^u*f^s: T' = T - [theta(P,phi,f) - theta(P_ref,phi_ref,f_ref)],
        collapsing all conditions onto the reference rise curve (like normalizing IDT to the median condition);
        Figure (f): original vs fitted temperature-rise parity plot (linear, prefit and final-fit sets).
        All rises use the physical basis (calculate_delta_Tcf defaults to no C0 smoothing).

        Args:
            fuel: Fuel name
            td: dict from prepare_temperature_data (xdata=(p,T,phi,f), target=DeltaTcf data/K)
            prefit_model: TwoStageIDTModel instance with the prefit parameters
            final_model: TwoStageIDTModel instance with the total-fit parameters
        """
        xdata = td['xdata']
        p = np.asarray(xdata[0], dtype=float)
        T = np.asarray(xdata[1], dtype=float)
        phi = np.asarray(xdata[2], dtype=float)
        f_molar = np.asarray(xdata[3], dtype=float)
        y_data = np.asarray(td['target'], dtype=float)
        if not np.isfinite(y_data).all() or y_data.size == 0:
            print('Temperature-rise plots skipped: no valid temperature-rise data')
            return
        p_ref, phi_ref, f_ref = np.median(p), np.median(phi), np.median(f_molar)

        y_prefit = np.asarray(prefit_model.calculate_delta_Tcf(*xdata), dtype=float)
        y_final = np.asarray(final_model.calculate_delta_Tcf(*xdata), dtype=float)
        rmse_prefit = float(np.sqrt(np.mean((y_prefit - y_data) ** 2)))
        rmse_final = float(np.sqrt(np.mean((y_final - y_data) ** 2)))

        # Figure (e): normalized temperature vs temperature rise (data and model curves both shifted to the reference condition)
        fig_e, ax_e = plt.subplots(figsize=tuple(self.plotting['panel_figure_size']))
        for model, data_color, data_marker, line_color, rmse, data_label, curve_label in (
                (prefit_model, 'k', 'o', 'k', rmse_prefit,
                 f'Data, prefit-normalized (RMSE = {rmse_prefit:.1f} K)', 'Prefit curve @ ref'),
                (final_model, 'red', '^', 'red', rmse_final,
                 f'Data, total-fit-normalized (RMSE = {rmse_final:.1f} K)', 'Total-fit curve @ ref')):
            k_clip = np.clip(model.k, -10, 10)
            theta = model.Teq * p**k_clip * phi**model.u * f_molar**model.s
            theta_ref = model.Teq * p_ref**k_clip * phi_ref**model.u * f_ref**model.s
            T_norm = T - (theta - theta_ref)
            ax_e.scatter(T_norm, y_data, color=data_color, marker=data_marker,
                         s=26, alpha=0.7, label=data_label)
            T_grid = np.linspace(T_norm.min(), T_norm.max(), 200)
            ax_e.plot(T_grid, np.maximum(model.w * (T_grid - theta_ref), 0.0),
                      '-', color=line_color, lw=1.8, label=curve_label)
        ax_e.set_xlabel('Normalized temperature / K')
        ax_e.set_ylabel(r'$\Delta T_{cf}$ / K')
        ax_e.set_ylim(bottom=0)
        ax_e.set_title(f'{fuel}: $\\Delta T_{{cf}}$ normalized to '
                       f'P={p_ref:.1f} bar, $\\varphi$={phi_ref:.3f}, f={f_ref:.4f}')
        ax_e.legend()
        self._finalize_and_save_panel(fig_e, fuel, 'Trise')

        # Figure (f): original vs fitted temperature-rise parity plot (linear)
        fig_f, ax_f = plt.subplots(figsize=tuple(self.plotting['scatter_figure_size']))
        plot_min = 0.0
        plot_max = 1.05 * max(y_data.max(), y_prefit.max(), y_final.max())
        ax_f.scatter(y_data, y_prefit, color='k', marker='s', s=26, alpha=0.7,
                     label='Prefit')
        ax_f.scatter(y_data, y_final, color='red', marker='^', s=26, alpha=0.7,
                     label='Total fit')
        ax_f.plot([plot_min, plot_max], [plot_min, plot_max], ls='--', color='0.5',
                  label=self.plotting['legend_labels']['ideal_fit'])
        ax_f.set_xlim(plot_min, plot_max)
        ax_f.set_ylim(plot_min, plot_max)
        ax_f.set_xlabel(r'Original $\Delta T_{cf}$ / K')
        ax_f.set_ylabel(r'Fitted $\Delta T_{cf}$ / K')
        ax_f.set_title(f'{fuel}: Original vs Fitted temperature rise')
        ax_f.legend()
        ax_f.set_aspect('equal', adjustable='box')
        self._finalize_and_save_panel(fig_f, fuel, 'Trise_scatter')
    
    def _safe_savefig(self, fig, path, **kwargs):
        """Save the figure; if the target file is locked (e.g. by an image viewer or antivirus), delete and retry,
        and if that still fails, write a temporary file and then replace
        
        Args:
            fig: Matplotlib figure object
            path: Output file path
            **kwargs: Arguments passed to fig.savefig
        """
        try:
            fig.savefig(path, **kwargs)
        except OSError:
            if os.path.exists(path):
                os.remove(path)
            try:
                fig.savefig(path, **kwargs)
            except OSError:
                tmp_path = path + '.tmp'
                fig.savefig(tmp_path, **kwargs)
                os.replace(tmp_path, path)
    
    def _finalize_and_save_panel(self, fig, fuel, suffix):
        """Apply the publication layout to a single figure and save it (600 DPI PNG)
        
        Args:
            fig: Matplotlib figure object
            fuel: Fuel name
            suffix: Filename suffix used to distinguish the four figures
        """
        fig.tight_layout()
        panel_dpi = self.plotting.get('panel_dpi', self.plotting['dpi'])
        png_name = os.path.join(self.result_dir, f'fit_plot_{fuel}_{suffix}.png')
        self._safe_savefig(fig, png_name, dpi=panel_dpi, bbox_inches='tight')
        print(f'Panel plot saved to {png_name}')
        plt.close(fig)
    
    def _plot_first_stage(self, ax, fuel, df_sorted_filtered_1st, popt_1st,
                          median_phi, median_fuel_molar_fraction, median_pressure,
                          fit_function_1st, genetic_algorithm_config, data_columns,
                          alt_popt_1st=None):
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

            # Alternative LS result: draw a second curve (normalized the same way using the alt's own exponents)
            if alt_popt_1st is not None:
                phi_scaling_alt = (df_sorted_filtered_1st[data_columns['phi']] / median_phi) ** alt_popt_1st[1]
                fuel_scaling_alt = (df_sorted_filtered_1st[data_columns['fuel_molar_fraction']] / median_fuel_molar_fraction) ** alt_popt_1st[2]
                pressure_scaling_alt = (df_sorted_filtered_1st[data_columns['pressure']] / median_pressure) ** alt_popt_1st[3]
                y_pred_1st_alt = fit_function_1st(x_pred_1st, *alt_popt_1st) / (
                    phi_scaling_alt * fuel_scaling_alt * pressure_scaling_alt)
                ax.plot(x_plot_1st, y_pred_1st_alt, 'b--',
                        label=self.plotting['legend_labels']['alt_fitted_curve'])
            
            # Add optimization method to the plot title
            optimization_method = self._optimization_method_label(genetic_algorithm_config, '1st')
            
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
                        median_fuel_molar_fraction, median_pressure, genetic_algorithm_config, data_columns, model,
                        alt_model=None):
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
        optimization_method = self._optimization_method_label(genetic_algorithm_config, 'total')
        
        # Plot individual components for debugging
        # ax.plot(x_plot_total_all, y_pred_1st, 'g--', label='First Stage (y_pred_1st)')
        # ax.plot(x_plot_total_all, y_pred_cf, 'b--', label='Cross Term (y_pred_cf)')
        # ax.plot(x_plot_total_all, y_pred_hi, 'm--', label='High Temp (y_pred_hi)')
        
        # Plot total fitted curve
        ax.plot(x_plot_total_all, y_pred_total, 'r-', label=self.plotting['legend_labels']['fitted_curve'])

        # Alternative LS result curve (same method: total IDT under median conditions)
        if alt_model is not None:
            y_pred_total_alt = alt_model.calculate_idt(*x_pred_all_cf)
            ax.plot(x_plot_total_all, y_pred_total_alt, 'b--',
                    label=self.plotting['legend_labels']['alt_fitted_curve'])
        
        ax.set_yscale('log')
        ax.set_xlabel(self.plotting['axis_labels']['inv_temp'])
        ax.set_ylabel(self.plotting['axis_labels']['total_idt'])
        
        # Add normalization parameters to the plot title
        ax.set_title(f'{fuel} Total IDT Fit (Log R2 = {log_r2_total:.3f}, {optimization_method})\n' \
                     f'Normalized: φ={median_phi:.3f}, f={median_fuel_molar_fraction:.3f}, P={median_pressure:.1f} bar')
        ax.legend()
    
    def _plot_first_stage_scatter(self, ax, fuel, df_sorted_filtered_1st, popt_1st,
                                 fit_function_1st, genetic_algorithm_config, data_columns,
                                 alt_popt_1st=None):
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
            y_fit_1st_alt = fit_function_1st(x_pred_scatter_1st, *alt_popt_1st) if alt_popt_1st is not None else None

            has_positive_idt_1st = (df_sorted_filtered_1st[data_columns['idt_first_stage']] > 0).all()
            has_positive_fit_1st = (np.asarray(y_fit_1st_scatter) > 0).all() and (
                y_fit_1st_alt is None or (np.asarray(y_fit_1st_alt) > 0).all())
            use_log_scale_1st = has_positive_idt_1st and has_positive_fit_1st

            valid_idt_1st = df_sorted_filtered_1st[data_columns['idt_first_stage']]
            valid_fit_1st = y_fit_1st_scatter
            fit_range_1st = np.asarray(valid_fit_1st) if y_fit_1st_alt is None else np.concatenate(
                [np.asarray(valid_fit_1st), np.asarray(y_fit_1st_alt)])

            if use_log_scale_1st:
                min_val_1st = min(min(valid_idt_1st), min(fit_range_1st))
                max_val_1st = max(max(valid_idt_1st), max(fit_range_1st))
            else:
                min_val_1st = max(min(min(valid_idt_1st), min(fit_range_1st)), 0)
                max_val_1st = max(max(valid_idt_1st), max(fit_range_1st))
            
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
                if y_fit_1st_alt is not None:
                    ax.scatter(valid_idt_1st, y_fit_1st_alt, alpha=0.6, marker='x', color='blue',
                               label=self.plotting['legend_labels']['alt_fitted_curve'])
                ax.plot([plot_min_1st, plot_max_1st], [plot_min_1st, plot_max_1st], 'r--', label=self.plotting['legend_labels']['ideal_fit'])
                ax.set_xlim(plot_min_1st, plot_max_1st)
                ax.set_ylim(plot_min_1st, plot_max_1st)
            
            scale_type_1st = 'Log-Log' if use_log_scale_1st else 'Linear'
            optimization_method = self._optimization_method_label(genetic_algorithm_config, '1st')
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
                               fit_function_total, genetic_algorithm_config, data_columns,
                               alt_popt_total=None):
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
        # Drop rows with empty idt_total to avoid NaN propagating through min/max
        df_sorted_total = df_sorted.dropna(subset=[data_columns['idt_total']]).copy()

        p_plot_all = df_sorted_total[data_columns['pressure']].values
        T_plot_all = df_sorted_total[data_columns['temperature']].values
        phi_plot_all = df_sorted_total[data_columns['phi']].values
        f_molar_plot_all = df_sorted_total[data_columns['fuel_molar_fraction']].values
        x_pred_all = (p_plot_all, T_plot_all, phi_plot_all, f_molar_plot_all)

        y_fit_total_all = fit_function_total(x_pred_all, *popt_total)
        y_fit_total_alt = fit_function_total(x_pred_all, *alt_popt_total) if alt_popt_total is not None else None
        fit_range_total = np.asarray(y_fit_total_all) if y_fit_total_alt is None else np.concatenate(
            [np.asarray(y_fit_total_all), np.asarray(y_fit_total_alt)])

        min_val_total = min(min(df_sorted_total[data_columns['idt_total']]), min(fit_range_total))
        max_val_total = max(max(df_sorted_total[data_columns['idt_total']]), max(fit_range_total))
        plot_min_total = max(min_val_total*0.95, 1e-3)
        plot_max_total = max_val_total * 1.05

        ax.set_xscale('log')
        ax.set_yscale('log')
        # Ensure valid limits before setting
        if plot_max_total > plot_min_total:
            ax.scatter(df_sorted_total[data_columns['idt_total']], y_fit_total_all, alpha=0.6, label=self.plotting['legend_labels']['data_points'])
            if y_fit_total_alt is not None:
                ax.scatter(df_sorted_total[data_columns['idt_total']], y_fit_total_alt, alpha=0.6, marker='x', color='blue',
                           label=self.plotting['legend_labels']['alt_fitted_curve'])
            ax.plot([plot_min_total, plot_max_total], [plot_min_total, plot_max_total], 'r--', label=self.plotting['legend_labels']['ideal_fit'])
            ax.set_xlim(plot_min_total, plot_max_total)
            ax.set_ylim(plot_min_total, plot_max_total)
        ax.set_xlabel(self.plotting['axis_labels']['original_total'])
        ax.set_ylabel(self.plotting['axis_labels']['fitted_total'])
        
        # Add optimization method to the plot title
        optimization_method = self._optimization_method_label(genetic_algorithm_config, 'total')
        ax.set_title(f'{fuel}: Original vs Fitted Total IDT ({optimization_method})')
        ax.legend()
        ax.set_aspect('equal', adjustable='box')
    
    def plot_idt_curves(self, fuel, model, pressure, temperature_range, phi, f_molar, alt_model=None):
        """Plot IDT curves (idt_1st, idt_hi, idt_cf, idt_total) vs 1000/T
        
        Args:
            fuel: Fuel name
            model: TwoStageIDTModel instance
            pressure: Pressure in bar
            temperature_range: Temperature range in Kelvin
            phi: Equivalence ratio
            f_molar: Fuel molar fraction
            alt_model: Alternative TwoStageIDTModel instance (optional)
        """
        T = temperature_range
        inv_T = 1000 / T  # 1000/T, x-axis
        
        # Calculate various IDT components
        idt_1st = model.calculate_idt_1st(pressure, T, phi, f_molar)
        idt_hi = model.calculate_idt_hi(pressure, T, phi, f_molar)
        idt_cf = model.calculate_idt_cf(pressure, T, phi, f_molar)
        idt_total = model.calculate_idt(pressure, T, phi, f_molar)
        
        # model.calculate_idt* output already shares the fitted-data unit (ms); no need to multiply by 1000
        idt_1st_ms = idt_1st
        idt_hi_ms = idt_hi
        idt_cf_ms = idt_cf
        idt_total_ms = idt_total
        
        # Create figure
        plt.figure(figsize=(10, 6))
        
        # Plot curves
        plt.plot(inv_T, idt_1st_ms, label='IDT_1st', color='blue', linestyle='-.', linewidth=2)
        plt.plot(inv_T, idt_hi_ms, label='IDT_hi', color='green', linestyle='--', linewidth=2)
        plt.plot(inv_T, idt_cf_ms, label='IDT_cf', color='orange', linestyle=':', linewidth=2)
        plt.plot(inv_T, idt_total_ms, label='IDT_total', color='red', linestyle='-', linewidth=2)

        # Alternative LS result: overlay a second total curve (again without multiplying by 1000)
        if alt_model is not None:
            idt_total_alt_ms = alt_model.calculate_idt(pressure, T, phi, f_molar)
            plt.plot(inv_T, idt_total_alt_ms, label='IDT_total (Alt LS)', color='magenta', linestyle='--', linewidth=2)
        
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
        self._safe_savefig(plt.gcf(), save_path, dpi=300)
        plt.close()
        
        print(f"IDT model plot saved to: {save_path}")