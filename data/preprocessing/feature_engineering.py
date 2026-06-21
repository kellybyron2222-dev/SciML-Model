"""
Feature engineering module for multi-modal data integration.
Extracts and creates features from various data modalities for machine learning.
"""

import numpy as np
import pandas as pd
import xarray as xr
from typing import Dict, List, Optional, Tuple, Union
from scipy import stats
from scipy.signal import spectrogram, welch
from scipy.ndimage import gaussian_filter, sobel
from sklearn.decomposition import PCA
import warnings

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.logging import SciMLLogger


class WellLogFeatureEngineer:
    """Engineer features from well log data."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize well log feature engineer.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("well_log_feature_engineer")
    
    def calculate_derivatives(self, df: pd.DataFrame,
                             curves: List[str],
                             depth_col: str = 'DEPT') -> pd.DataFrame:
        """
        Calculate depth derivatives of well log curves.
        
        Args:
            df: DataFrame with well log data
            curves: List of curves to differentiate
            depth_col: Depth column name
            
        Returns:
            DataFrame with derivative features
        """
        df_features = df.copy()
        
        if depth_col not in df.columns:
            self.logger.warning(f"Depth column {depth_col} not found")
            return df_features
        
        depth = df[depth_col].values
        
        for curve in curves:
            if curve in df.columns:
                # Calculate first derivative
                curve_values = df[curve].values
                derivative = np.gradient(curve_values, depth)
                df_features[f'{curve}_DERIV'] = derivative
                
                # Calculate second derivative
                second_derivative = np.gradient(derivative, depth)
                df_features[f'{curve}_DERIV2'] = second_derivative
        
        self.logger.info(f"Calculated derivatives for {len(curves)} curves")
        return df_features
    
    def calculate_moving_statistics(self, df: pd.DataFrame,
                                   curves: List[str],
                                   window_size: int = 5) -> pd.DataFrame:
        """
        Calculate moving window statistics for well log curves.
        
        Args:
            df: DataFrame with well log data
            curves: List of curves to analyze
            window_size: Window size for moving statistics
            
        Returns:
            DataFrame with moving statistics features
        """
        df_features = df.copy()
        
        for curve in curves:
            if curve in df.columns:
                curve_values = df[curve].values
                
                # Moving average
                df_features[f'{curve}_MA{window_size}'] = pd.Series(curve_values).rolling(
                    window=window_size, center=True, min_periods=1
                ).mean().values
                
                # Moving standard deviation
                df_features[f'{curve}_STD{window_size}'] = pd.Series(curve_values).rolling(
                    window=window_size, center=True, min_periods=1
                ).std().values
                
                # Moving min/max
                df_features[f'{curve}_MIN{window_size}'] = pd.Series(curve_values).rolling(
                    window=window_size, center=True, min_periods=1
                ).min().values
                df_features[f'{curve}_MAX{window_size}'] = pd.Series(curve_values).rolling(
                    window=window_size, center=True, min_periods=1
                ).max().values
        
        self.logger.info(f"Calculated moving statistics for {len(curves)} curves")
        return df_features
    
    def calculate_ratios(self, df: pd.DataFrame,
                       ratio_pairs: List[Tuple[str, str]]) -> pd.DataFrame:
        """
        Calculate ratios between well log curves.
        
        Args:
            df: DataFrame with well log data
            ratio_pairs: List of (numerator, denominator) curve pairs
            
        Returns:
            DataFrame with ratio features
        """
        df_features = df.copy()
        
        for num, denom in ratio_pairs:
            if num in df.columns and denom in df.columns:
                # Avoid division by zero
                denom_values = df[denom].values
                denom_values = np.where(np.abs(denom_values) < 1e-10, 1e-10, denom_values)
                
                ratio = df[num].values / denom_values
                df_features[f'{num}_OVER_{denom}'] = ratio
        
        self.logger.info(f"Calculated {len(ratio_pairs)} ratios")
        return df_features
    
    def calculate_pca_features(self, df: pd.DataFrame,
                              curves: List[str],
                              n_components: int = 3) -> pd.DataFrame:
        """
        Calculate PCA features from well log curves.
        
        Args:
            df: DataFrame with well log data
            curves: List of curves for PCA
            n_components: Number of PCA components
            
        Returns:
            DataFrame with PCA features
        """
        df_features = df.copy()
        
        # Select valid data
        valid_curves = [c for c in curves if c in df.columns]
        
        if len(valid_curves) < 2:
            self.logger.warning("Need at least 2 curves for PCA")
            return df_features
        
        # Extract data and handle NaN values
        data_matrix = df[valid_curves].values
        mask = ~np.isnan(data_matrix).any(axis=1)
        data_valid = data_matrix[mask]
        
        if len(data_valid) < n_components:
            self.logger.warning("Not enough valid samples for PCA")
            return df_features
        
        # Perform PCA
        pca = PCA(n_components=n_components)
        pca_features = pca.fit_transform(data_valid)
        
        # Add to DataFrame
        for i in range(n_components):
            pca_col = np.full(len(df), np.nan)
            pca_col[mask] = pca_features[:, i]
            df_features[f'PCA_{i+1}'] = pca_col
        
        self.logger.info(f"Calculated {n_components} PCA components")
        return df_features
    
    def calculate_rock_physics_parameters(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate rock physics parameters from well logs.
        
        Args:
            df: DataFrame with well log data
            
        Returns:
            DataFrame with rock physics features
        """
        df_features = df.copy()
        
        # Acoustic impedance
        if 'VP' in df.columns and 'RHOB' in df.columns:
            df_features['AI'] = df['VP'] * df['RHOB']
        
        # Poisson's ratio (simplified)
        if 'VP' in df.columns and 'VS' in df.columns:
            vp_vs = df['VP'] / df['VS']
            df_features['POISSON'] = (vp_vs**2 - 2) / (2 * (vp_vs**2 - 1))
        
        # Lambda-Rho and Mu-Rho
        if 'VP' in df.columns and 'VS' in df.columns and 'RHOB' in df.columns:
            vp = df['VP'].values
            vs = df['VS'].values
            rho = df['RHOB'].values
            
            lambda_rho = rho * (vp**2 - 2 * vs**2)
            mu_rho = rho * vs**2
            
            df_features['LAMBDA_RHO'] = lambda_rho
            df_features['MU_RHO'] = mu_rho
        
        self.logger.info("Calculated rock physics parameters")
        return df_features


class SeismicFeatureEngineer:
    """Engineer features from seismic data."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize seismic feature engineer.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("seismic_feature_engineer")
    
    def calculate_spectral_decomposition(self, data: np.ndarray,
                                        sample_rate: float,
                                        frequency_bands: List[Tuple[float, float]]) -> Dict[str, np.ndarray]:
        """
        Calculate spectral decomposition of seismic data.
        
        Args:
            data: 2D seismic data (traces, samples)
            sample_rate: Sample rate in Hz
            frequency_bands: List of (min_freq, max_freq) tuples
            
        Returns:
            Dictionary of frequency band volumes
        """
        frequency_volumes = {}
        
        for i, (fmin, fmax) in enumerate(frequency_bands):
            # Apply bandpass filter (simplified)
            from scipy.signal import butter, filtfilt
            
            nyquist = sample_rate / 2
            low = fmin / nyquist
            high = fmax / nyquist
            
            b, a = butter(4, [low, high], btype='band')
            
            filtered_data = np.zeros_like(data)
            for j in range(data.shape[0]):
                filtered_data[j, :] = filtfilt(b, a, data[j, :])
            
            band_name = f'FREQ_{fmin}_{fmax}'
            frequency_volumes[band_name] = filtered_data
        
        self.logger.info(f"Calculated spectral decomposition for {len(frequency_bands)} bands")
        return frequency_volumes
    
    def calculate_coherence(self, data: np.ndarray,
                          window_size: int = 10) -> np.ndarray:
        """
        Calculate seismic coherence.
        
        Args:
            data: 2D seismic data
            window_size: Window size for coherence calculation
            
        Returns:
            Coherence array
        """
        coherence = np.zeros(data.shape)
        
        for i in range(window_size, data.shape[0] - window_size):
            # Extract window
            window = data[i-window_size:i+window_size, :]
            
            # Calculate coherence (simplified)
            # In practice, would use more sophisticated algorithm
            trace_mean = np.mean(window, axis=0)
            coherence[i, :] = 1 - np.std(window, axis=0) / (np.abs(trace_mean) + 1e-10)
        
        self.logger.info("Calculated seismic coherence")
        return coherence
    
    def calculate_avo_attributes(self, data: np.ndarray,
                                offsets: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Calculate AVO (Amplitude vs Offset) attributes.
        
        Args:
            data: 3D seismic data (traces, samples, offsets)
            offsets: Offset values
            
        Returns:
            Dictionary of AVO attributes
        """
        avo_attributes = {}
        
        # Intercept (AVO gradient)
        if data.shape[2] > 1:
            # Fit linear model to amplitude vs offset
            intercept = np.mean(data, axis=2)  # Simplified
            gradient = np.zeros_like(intercept)
            
            for i in range(data.shape[0]):
                for j in range(data.shape[1]):
                    if data.shape[2] > 1:
                        amplitudes = data[i, j, :]
                        if not np.all(np.isnan(amplitudes)):
                            # Linear fit
                            coeffs = np.polyfit(offsets, amplitudes, 1)
                            gradient[i, j] = coeffs[0]
            
            avo_attributes['intercept'] = intercept
            avo_attributes['gradient'] = gradient
            avo_attributes['product'] = intercept * gradient
        
        self.logger.info("Calculated AVO attributes")
        return avo_attributes
    
    def calculate_edge_detection(self, data: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Calculate edge detection attributes.
        
        Args:
            data: 2D seismic data
            
        Returns:
            Dictionary of edge detection attributes
        """
        edge_attributes = {}
        
        # Sobel edge detection
        edge_x = sobel(data, axis=0)
        edge_y = sobel(data, axis=1)
        edge_magnitude = np.sqrt(edge_x**2 + edge_y**2)
        
        edge_attributes['edge_x'] = edge_x
        edge_attributes['edge_y'] = edge_y
        edge_attributes['edge_magnitude'] = edge_magnitude
        
        self.logger.info("Calculated edge detection attributes")
        return edge_attributes


class GravityFeatureEngineer:
    """Engineer features from gravity data."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize gravity feature engineer.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("gravity_feature_engineer")
    
    def calculate_gradients(self, data: np.ndarray,
                           resolution: float = 1.0) -> Dict[str, np.ndarray]:
        """
        Calculate gravity gradients.
        
        Args:
            data: 2D gravity data
            resolution: Grid resolution
            
        Returns:
            Dictionary of gradient arrays
        """
        from scipy.ndimage import gradient
        
        gradients = {}
        
        # Horizontal and vertical gradients
        grad_y, grad_x = gradient(data, resolution)
        
        gradients['grad_x'] = grad_x
        gradients['grad_y'] = grad_y
        gradients['grad_magnitude'] = np.sqrt(grad_x**2 + grad_y**2)
        
        # Second derivatives
        grad_yy, grad_xx = gradient(grad_y, resolution)
        gradients['grad_xx'] = grad_xx
        gradients['grad_yy'] = grad_yy
        
        self.logger.info("Calculated gravity gradients")
        return gradients
    
    def calculate_wavelength_filtering(self, data: np.ndarray,
                                      wavelengths: List[float]) -> Dict[str, np.ndarray]:
        """
        Apply wavelength filtering to gravity data.
        
        Args:
            data: 2D gravity data
            wavelengths: List of wavelengths to filter
            
        Returns:
            Dictionary of filtered arrays
        """
        from scipy.ndimage import gaussian_filter
        
        filtered_data = {}
        
        for wavelength in wavelengths:
            # Convert wavelength to sigma for Gaussian filter
            sigma = wavelength / (2 * np.sqrt(2 * np.log(2)))
            
            filtered = gaussian_filter(data, sigma=sigma)
            filtered_data[f'wavelength_{wavelength}'] = filtered
        
        self.logger.info(f"Applied wavelength filtering for {len(wavelengths)} wavelengths")
        return filtered_data
    
    def calculate_tilt_derivative(self, data: np.ndarray,
                                resolution: float = 1.0) -> np.ndarray:
        """
        Calculate tilt derivative of gravity data.
        
        Args:
            data: 2D gravity data
            resolution: Grid resolution
            
        Returns:
            Tilt derivative array
        """
        from scipy.ndimage import gradient
        
        grad_y, grad_x = gradient(data, resolution)
        grad_hv = np.sqrt(grad_x**2 + grad_y**2)
        
        # Tilt derivative
        tilt = np.arctan2(grad_hv, np.abs(data) + 1e-10)
        
        self.logger.info("Calculated tilt derivative")
        return tilt


class MultiModalFeatureEngineer:
    """Engineer features from multiple data modalities."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize multi-modal feature engineer.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("multi_modal_feature_engineer")
        self.well_engineer = WellLogFeatureEngineer(logger)
        self.seismic_engineer = SeismicFeatureEngineer(logger)
        self.gravity_engineer = GravityFeatureEngineer(logger)
    
    def engineer_features(self, data_dict: Dict[str, Union[pd.DataFrame, np.ndarray, xr.Dataset]],
                        data_type: str,
                        **kwargs) -> Dict[str, Union[pd.DataFrame, np.ndarray, xr.Dataset]]:
        """
        Engineer features for a specific data type.
        
        Args:
            data_dict: Dictionary of data to engineer features for
            data_type: Type of data ('well_logs', 'seismic', 'gravity')
            **kwargs: Additional parameters for feature engineering
            
        Returns:
            Dictionary of data with engineered features
        """
        engineered_dict = {}
        
        if data_type == 'well_logs':
            for name, df in data_dict.items():
                if isinstance(df, pd.DataFrame):
                    # Calculate derivatives
                    curves = kwargs.get('curves', ['GR', 'RHOB', 'NPHI'])
                    df = self.well_engineer.calculate_derivatives(df, curves)
                    
                    # Calculate moving statistics
                    df = self.well_engineer.calculate_moving_statistics(df, curves)
                    
                    # Calculate rock physics parameters
                    df = self.well_engineer.calculate_rock_physics_parameters(df)
                    
                    engineered_dict[name] = df
        
        elif data_type == 'seismic':
            for name, data in data_dict.items():
                if isinstance(data, np.ndarray):
                    # Calculate edge detection
                    edge_attrs = self.seismic_engineer.calculate_edge_detection(data)
                    
                    # Combine with original data
                    engineered_dict[name] = {
                        'original': data,
                        'edge_attributes': edge_attrs
                    }
        
        elif data_type == 'gravity':
            for name, data in data_dict.items():
                if isinstance(data, np.ndarray):
                    # Calculate gradients
                    gradients = self.gravity_engineer.calculate_gradients(data)
                    
                    # Calculate tilt derivative
                    tilt = self.gravity_engineer.calculate_tilt_derivative(data)
                    
                    engineered_dict[name] = {
                        'original': data,
                        'gradients': gradients,
                        'tilt': tilt
                    }
        
        else:
            self.logger.warning(f"Unknown data type: {data_type}")
            return data_dict
        
        self.logger.info(f"Engineered features for {len(engineered_dict)} {data_type} datasets")
        return engineered_dict
    
    def create_cross_modal_features(self, well_data: Dict[str, pd.DataFrame],
                                  seismic_data: Dict[str, np.ndarray],
                                  alignment_info: Dict[str, Dict]) -> Dict[str, np.ndarray]:
        """
        Create features that combine multiple modalities.
        
        Args:
            well_data: Dictionary of well DataFrames
            seismic_data: Dictionary of seismic arrays
            alignment_info: Well-seismic alignment information
            
        Returns:
            Dictionary of cross-modal features
        """
        cross_modal_features = {}
        
        for well_name, well_df in well_data.items():
            if well_name in alignment_info:
                align = alignment_info[well_name]
                
                # Extract well log at seismic location
                if 'seismic' in seismic_data:
                    seismic = seismic_data['seismic']
                    
                    # Get seismic trace at well location
                    x_idx = align['x_idx']
                    y_idx = align['y_idx']
                    
                    if isinstance(seismic, dict) and 'original' in seismic:
                        seismic_trace = seismic['original'][y_idx, :]
                    else:
                        seismic_trace = seismic[y_idx, :]
                    
                    # Calculate correlation between well logs and seismic
                    if 'GR' in well_df.columns:
                        gr_values = well_df['GR'].values
                        
                        # Resample to match seismic length (simplified)
                        gr_resampled = np.interp(
                            np.linspace(0, len(gr_values)-1, len(seismic_trace)),
                            np.arange(len(gr_values)),
                            gr_values
                        )
                        
                        # Calculate correlation
                        correlation = np.corrcoef(gr_resampled, seismic_trace)[0, 1]
                        
                        cross_modal_features[f'{well_name}_seismic_corr'] = correlation
        
        self.logger.info(f"Created cross-modal features for {len(cross_modal_features)} wells")
        return cross_modal_features
