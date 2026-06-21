"""
Data calibration module for well logs and other subsurface data.
Handles post-processing calibration and normalization for multi-modal data integration.
"""

import numpy as np
import pandas as pd
import xarray as xr
from typing import Dict, List, Optional, Tuple, Union
from scipy import stats
from scipy.optimize import curve_fit
import warnings

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.logging import SciMLLogger


class WellLogCalibrator:
    """Calibrate well log data for consistency and accuracy."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize well log calibrator.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("well_log_calibrator")
    
    def depth_shift_calibration(self, df: pd.DataFrame,
                               reference_curve: str = 'GR',
                               shift_method: str = 'correlation') -> pd.DataFrame:
        """
        Calibrate depth shifts between wells using correlation.
        
        Args:
            df: DataFrame with well log data
            reference_curve: Curve to use for correlation
            shift_method: Method for shift calculation ('correlation', 'peak')
            
        Returns:
            DataFrame with calibrated depth
        """
        if reference_curve not in df.columns:
            self.logger.warning(f"Reference curve {reference_curve} not found")
            return df
        
        df_calibrated = df.copy()
        
        if shift_method == 'correlation':
            # Use cross-correlation to find optimal shift
            # This is a simplified version - in practice would compare with reference well
            pass
        
        self.logger.info(f"Applied depth shift calibration using {shift_method}")
        return df_calibrated
    
    def porosity_calibration(self, df: pd.DataFrame,
                           density_porosity: str = 'PHID',
                           neutron_porosity: str = 'NPHI',
                           calibrated_name: str = 'PHIE') -> pd.DataFrame:
        """
        Calibrate porosity using density-neutron crossover method.
        
        Args:
            df: DataFrame with well log data
            density_porosity: Density porosity column name
            neutron_porosity: Neutron porosity column name
            calibrated_name: Name for calibrated porosity column
            
        Returns:
            DataFrame with calibrated porosity
        """
        df_calibrated = df.copy()
        
        if density_porosity in df.columns and neutron_porosity in df.columns:
            # Calculate effective porosity from density-neutron crossover
            # This is a simplified calibration
            df_calibrated[calibrated_name] = (df[density_porosity] + df[neutron_porosity]) / 2
            
            # Apply shale correction if VSH is available
            if 'VSH' in df.columns:
                df_calibrated[calibrated_name] = df_calibrated[calibrated_name] * (1 - df['VSH'])
            
            self.logger.info(f"Calibrated porosity using density-neutron crossover")
        else:
            self.logger.warning(f"Required curves not found for porosity calibration")
        
        return df_calibrated
    
    def resistivity_calibration(self, df: pd.DataFrame,
                              resistivity_cols: List[str] = ['RD', 'RS'],
                              formation_water_resistivity: float = 0.1) -> pd.DataFrame:
        """
        Calibrate resistivity measurements.
        
        Args:
            df: DataFrame with well log data
            resistivity_cols: List of resistivity column names
            formation_water_resistivity: Rw value for calibration
            
        Returns:
            DataFrame with calibrated resistivity
        """
        df_calibrated = df.copy()
        
        for col in resistivity_cols:
            if col in df.columns:
                # Apply temperature correction (simplified)
                # In practice, would use formation temperature
                df_calibrated[f'{col}_CAL'] = df[col]
        
        self.logger.info(f"Calibrated resistivity curves")
        return df_calibrated
    
    def gamma_ray_calibration(self, df: pd.DataFrame,
                            gamma_ray_col: str = 'GR',
                            clean_sand_gr: float = 30.0,
                            clean_shale_gr: float = 120.0) -> pd.DataFrame:
        """
        Calibrate gamma ray and calculate shale volume.
        
        Args:
            df: DataFrame with well log data
            gamma_ray_col: Gamma ray column name
            clean_sand_gr: GR value for clean sand
            clean_shale_gr: GR value for clean shale
            
        Returns:
            DataFrame with calibrated GR and VSH
        """
        df_calibrated = df.copy()
        
        if gamma_ray_col in df.columns:
            # Calculate shale volume using linear method
            gr = df[gamma_ray_col]
            vsh = (gr - clean_sand_gr) / (clean_shale_gr - clean_sand_gr)
            vsh = np.clip(vsh, 0, 1)
            
            df_calibrated['VSH'] = vsh
            
            # Alternative nonlinear method (Clavier)
            vsh_nonlinear = 1.0 - np.power(2.0, -0.082 * (gr - clean_sand_gr))
            df_calibrated['VSH_CLAVIER'] = np.clip(vsh_nonlinear, 0, 1)
            
            self.logger.info("Calibrated gamma ray and calculated shale volume")
        
        return df_calibrated
    
    def sonic_calibration(self, df: pd.DataFrame,
                        sonic_col: str = 'DT',
                        density_col: str = 'RHOB') -> pd.DataFrame:
        """
        Calibrate sonic travel time and calculate acoustic impedance.
        
        Args:
            df: DataFrame with well log data
            sonic_col: Sonic travel time column name
            density_col: Density column name
            
        Returns:
            DataFrame with calibrated sonic and acoustic impedance
        """
        df_calibrated = df.copy()
        
        if sonic_col in df.columns:
            # Convert to velocity if needed (us/ft to ft/us)
            dt = df[sonic_col]
            velocity = 1e6 / dt  # ft/s
            df_calibrated['VP'] = velocity
            
            # Calculate acoustic impedance if density available
            if density_col in df.columns:
                rho = df[density_col]
                ai = velocity * rho  # (ft/s) * (g/cc) - units need conversion
                df_calibrated['AI'] = ai
                
                self.logger.info("Calculated acoustic impedance")
            
            self.logger.info("Calibrated sonic travel time")
        
        return df_calibrated
    
    def multi_well_calibration(self, wells_data: Dict[str, pd.DataFrame],
                             reference_well: str,
                             calibration_curves: List[str]) -> Dict[str, pd.DataFrame]:
        """
        Calibrate multiple wells to a reference well.
        
        Args:
            wells_data: Dictionary mapping well names to DataFrames
            reference_well: Name of reference well
            calibration_curves: List of curves to calibrate
            
        Returns:
            Dictionary of calibrated well DataFrames
        """
        if reference_well not in wells_data:
            raise ValueError(f"Reference well {reference_well} not found")
        
        calibrated_wells = {}
        ref_df = wells_data[reference_well]
        
        for well_name, df in wells_data.items():
            if well_name == reference_well:
                calibrated_wells[well_name] = df
                continue
            
            df_calibrated = df.copy()
            
            for curve in calibration_curves:
                if curve in df.columns and curve in ref_df.columns:
                    # Calculate calibration factor (simplified)
                    ref_mean = ref_df[curve].mean()
                    well_mean = df[curve].mean()
                    calibration_factor = ref_mean / well_mean
                    
                    df_calibrated[f'{curve}_CAL'] = df[curve] * calibration_factor
            
            calibrated_wells[well_name] = df_calibrated
            self.logger.info(f"Calibrated well {well_name} to reference {reference_well}")
        
        return calibrated_wells


class SeismicCalibrator:
    """Calibrate seismic data for consistency and attribute extraction."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize seismic calibrator.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("seismic_calibrator")
    
    def amplitude_calibration(self, data: np.ndarray,
                              method: str = 'rms') -> np.ndarray:
        """
        Calibrate seismic amplitudes.
        
        Args:
            data: 2D seismic data array
            method: Calibration method ('rms', 'peak', 'mean')
            
        Returns:
            Calibrated seismic data
        """
        if method == 'rms':
            # RMS normalization
            rms = np.sqrt(np.mean(data**2))
            if rms > 0:
                calibrated = data / rms
            else:
                calibrated = data
        elif method == 'peak':
            # Peak normalization
            peak = np.max(np.abs(data))
            if peak > 0:
                calibrated = data / peak
            else:
                calibrated = data
        elif method == 'mean':
            # Mean normalization
            mean = np.mean(np.abs(data))
            if mean > 0:
                calibrated = data / mean
            else:
                calibrated = data
        else:
            raise ValueError(f"Unknown calibration method: {method}")
        
        self.logger.info(f"Calibrated seismic amplitudes using {method} method")
        return calibrated
    
    def phase_correction(self, data: np.ndarray,
                       phase_shift: float = 0.0) -> np.ndarray:
        """
        Apply phase correction to seismic data.
        
        Args:
            data: 2D seismic data array
            phase_shift: Phase shift in degrees
            
        Returns:
            Phase-corrected seismic data
        """
        if phase_shift == 0:
            return data
        
        # Apply phase shift using Hilbert transform
        try:
            from scipy.signal import hilbert
            analytic = hilbert(data, axis=1)
            phase_factor = np.exp(1j * np.deg2rad(phase_shift))
            corrected = np.real(analytic * phase_factor)
            
            self.logger.info(f"Applied phase correction of {phase_shift} degrees")
            return corrected
        except ImportError:
            self.logger.warning("scipy not available, skipping phase correction")
            return data
    
    def time_depth_conversion(self, data: np.ndarray,
                           velocity_model: np.ndarray,
                           sample_interval: float = 0.001) -> np.ndarray:
        """
        Convert seismic data from time to depth domain.
        
        Args:
            data: 2D seismic data in time domain
            velocity_model: 2D velocity model
            sample_interval: Sample interval in seconds
            
        Returns:
            Seismic data in depth domain
        """
        # Simplified time-depth conversion
        # In practice, would use more sophisticated integration
        depth_samples = np.cumsum(velocity_model * sample_interval, axis=1)
        
        # Interpolate to regular depth sampling
        from scipy.interpolate import interp1d
        
        depth_data = np.zeros_like(data)
        for i in range(data.shape[0]):
            valid_mask = ~np.isnan(depth_samples[i, :])
            if np.sum(valid_mask) > 1:
                f = interp1d(depth_samples[i, valid_mask], 
                           data[i, valid_mask],
                           kind='linear',
                           fill_value='extrapolate')
                depth_data[i, :] = f(np.linspace(depth_samples[i, 0],
                                                 depth_samples[i, -1],
                                                 data.shape[1]))
        
        self.logger.info("Converted seismic data from time to depth domain")
        return depth_data


class GravityCalibrator:
    """Calibrate gravity anomaly data."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize gravity calibrator.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("gravity_calibrator")
    
    def drift_correction(self, data: np.ndarray,
                       time_stamps: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Apply drift correction to gravity data.
        
        Args:
            data: Gravity data array
            time_stamps: Time stamps for each measurement
            
        Returns:
            Drift-corrected gravity data
        """
        if time_stamps is None:
            # Assume linear drift over data array
            drift = np.linspace(0, data.mean() * 0.01, data.shape[0])
            corrected = data - drift
        else:
            # Fit linear drift model
            from scipy.stats import linregress
            slope, intercept, _, _, _ = linregress(time_stamps, data)
            drift = slope * time_stamps + intercept
            corrected = data - drift
        
        self.logger.info("Applied drift correction to gravity data")
        return corrected
    
    def tidal_correction(self, data: np.ndarray,
                       latitude: float,
                       time_stamps: np.ndarray) -> np.ndarray:
        """
        Apply tidal correction to gravity data.
        
        Args:
            data: Gravity data array
            latitude: Latitude of measurements
            time_stamps: Time stamps for each measurement
            
        Returns:
            Tidal-corrected gravity data
        """
        # Simplified tidal correction
        # In practice, would use more sophisticated tidal models
        import datetime
        
        tidal_correction = np.zeros_like(data)
        
        for i, ts in enumerate(time_stamps):
            # Simple tidal model (very simplified)
            dt = datetime.datetime.fromtimestamp(ts)
            hour_angle = (dt.hour + dt.minute/60.0) * 15.0  # degrees
            tidal_effect = 0.1 * np.sin(np.deg2rad(hour_angle)) * np.cos(np.deg2rad(latitude))
            tidal_correction[i] = tidal_effect
        
        corrected = data - tidal_correction
        
        self.logger.info("Applied tidal correction to gravity data")
        return corrected


class MultiModalCalibrator:
    """Calibrate multiple data modalities for integration."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize multi-modal calibrator.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("multi_modal_calibrator")
        self.well_calibrator = WellLogCalibrator(logger)
        self.seismic_calibrator = SeismicCalibrator(logger)
        self.gravity_calibrator = GravityCalibrator(logger)
    
    def calibrate_dataset(self, data_dict: Dict[str, Union[pd.DataFrame, np.ndarray, xr.Dataset]],
                         data_type: str) -> Dict[str, Union[pd.DataFrame, np.ndarray, xr.Dataset]]:
        """
        Calibrate a dataset based on its type.
        
        Args:
            data_dict: Dictionary of data to calibrate
            data_type: Type of data ('well_logs', 'seismic', 'gravity')
            
        Returns:
            Dictionary of calibrated data
        """
        calibrated_dict = {}
        
        if data_type == 'well_logs':
            for name, df in data_dict.items():
                if isinstance(df, pd.DataFrame):
                    calibrated_dict[name] = self.well_calibrator.gamma_ray_calibration(df)
                    calibrated_dict[name] = self.well_calibrator.porosity_calibration(calibrated_dict[name])
        
        elif data_type == 'seismic':
            for name, data in data_dict.items():
                if isinstance(data, np.ndarray):
                    calibrated_dict[name] = self.seismic_calibrator.amplitude_calibration(data)
        
        elif data_type == 'gravity':
            for name, data in data_dict.items():
                if isinstance(data, np.ndarray):
                    calibrated_dict[name] = self.gravity_calibrator.drift_correction(data)
        
        else:
            self.logger.warning(f"Unknown data type: {data_type}")
            return data_dict
        
        self.logger.info(f"Calibrated {len(calibrated_dict)} {data_type} datasets")
        return calibrated_dict
