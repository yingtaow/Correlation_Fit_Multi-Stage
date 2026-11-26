import numpy as np
import pandas as pd
import os
import yaml

class DataProcessor:
    """Data processing utilities for IDT model fitting
    This class handles data loading, filtering, and preparation for fitting.
    It loads setting from the config file.
    """
    def __init__(self, config_path):
        # Save config path for reference
        self.config_path = config_path
        
        # Load configuration
        self.config = self._load_config()
        
        # Resolve relative paths against the config file's directory so files are located correctly from any working directory
        config_dir = os.path.dirname(os.path.abspath(self.config_path))
        for path_key in ('data_file', 'result_dir'):
            if path_key in self.config['paths'] and not os.path.isabs(self.config['paths'][path_key]):
                self.config['paths'][path_key] = os.path.normpath(
                    os.path.join(config_dir, self.config['paths'][path_key]))
        
        # Extract idt data file path, results file path, and data columns 
        self.data_file = self.config['paths']['data_file']
        self.result_dir = self.config['paths']['result_dir']
        self.columns = self.config['columns']
        # Create result directory if it doesn't exist
        os.makedirs(self.result_dir, exist_ok=True)
        
        # Load IDT data directly
        self.df = pd.read_csv(self.data_file)
    
    def _load_config(self):
        """Load configuration from YAML file with proper boolean parsing"""
        try:
            with open(self.config_path, 'r', encoding='utf-8') as file:
                config = yaml.safe_load(file)
            
            # Ensure boolean values are correctly parsed
            if 'genetic_algorithm' in config:
                # Explicitly convert boolean fields
                bool_fields = ['use_ga_for_1st_stage', 'use_ga_for_total_stage', 
                             'use_both_methods_for_1st_stage', 'use_both_methods_for_total_stage']
                for field in bool_fields:
                    if field in config['genetic_algorithm']:
                        # Ensure Python boolean type, handle string 'false' cases
                        val = config['genetic_algorithm'][field]
                        if isinstance(val, str):
                            config['genetic_algorithm'][field] = val.lower() == 'true'
                        else:
                            config['genetic_algorithm'][field] = bool(val)
            
            # Parse top-level two_stage boolean field
            if 'two_stage' in config:
                val = config['two_stage']
                if isinstance(val, str):
                    config['two_stage'] = val.lower() == 'true'
                else:
                    config['two_stage'] = bool(val)
            else:
                config['two_stage'] = True
            
            return config
        except Exception as e:
            print(f"Error loading configuration file: {e}")
            raise
    
    def get_fuel_data(self, fuel):
        """Get data for a specific fuel     
        Args:
            fuel: Fuel name to filter            
        Returns:
            DataFrame containing filtered data for the specified fuel
        """
        # Filter data for current fuel
        return self.df[self.df[self.columns['fuel']] == fuel].copy()
    
    def prepare_fitting_data(self, fuel_df):
        """Prepare data for fitting       
        Args:
            fuel_df: DataFrame containing fuel data         
        Returns:
            Tuple containing (xdata, idt_1st_data, idt_total_data)
        """
        # Prepare fitting data
        p_data = fuel_df[self.columns['pressure']].values
        T_data = fuel_df[self.columns['temperature']].values
        phi_data = fuel_df[self.columns['phi']].values
        f_molar_data = fuel_df[self.columns['fuel_molar_fraction']].values
        xdata = (p_data, T_data, phi_data, f_molar_data)
        
        # First stage ignition delay time data
        # This will be processed further by the fitter
        idt_1st_data = fuel_df[self.columns['idt_first_stage']].values
        # Total ignition delay time data
        idt_total_data = fuel_df[self.columns['idt_total']].values
        
        return xdata, idt_1st_data, idt_total_data

    def prepare_temperature_data(self, fuel_df):
        """Extract first-stage temperature-rise labels for the pre-fit; all IDT data rows are kept (mask marks their origin).

        Returns None with a warning when the column is missing or valid positive temperature-rise points are insufficient; total fitting proceeds as usual.
        """
        opt = self.config.get('1st_Trise_fit', {})
        if not opt.get('enabled', False):
            return None
        col = self.columns.get('temperature_rise', 'DeltaTcf/K')
        if col not in fuel_df:
            print(f"Warning: temperature-rise column {col} not found, skipping temperature-rise pre-fit.")
            return None
        target = pd.to_numeric(fuel_df[col], errors='coerce').to_numpy(dtype=float)
        valid = np.isfinite(target) & (target > 0)
        min_points = int(self.config['fitting']['min_data_points'])
        if np.count_nonzero(valid) < min_points:
            print(f"Warning: only {np.count_nonzero(valid)} valid positive temperature-rise points"
                  f" (fewer than min_data_points={min_points}), skipping temperature-rise pre-fit.")
            return None
        xdata, _, _ = self.prepare_fitting_data(fuel_df)
        return {'xdata': tuple(v[valid] for v in xdata), 'target': target[valid],
                'mask': valid, 'source_column': col}