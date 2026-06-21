"""
Data normalization module for multi-modal data integration.
Handles standardization, min-max scaling, and robust normalization for various data types.
"""

import numpy as np
import pandas as pd
import xarray as xr
from typing import Dict, List, Optional, Tuple, Union
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler, QuantileTransformer
import warnings

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.logging import SciMLLogger


class DataNormalizer:
    """Normalize data for machine learning and multi-modal integration."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize data normalizer.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("data_normalizer")
        self.scalers = {}
    
    def standardize(self, data: Union[np.ndarray, pd.DataFrame],
                   feature_names: Optional[List[str]] = None) -> Union[np.ndarray, pd.DataFrame]:
        """
        Standardize data using z-score normalization (mean=0, std=1).
        
        Args:
            data: Data to standardize
            feature_names: List of feature names (for DataFrame)
            
        Returns:
            Standardized data
        """
        if isinstance(data, pd.DataFrame):
            scaler = StandardScaler()
            normalized = pd.DataFrame(
                scaler.fit_transform(data),
                columns=data.columns,
                index=data.index
            )
            self.scalers['standard'] = scaler
        else:
            scaler = StandardScaler()
            normalized = scaler.fit_transform(data.reshape(-1, 1)).flatten()
            self.scalers['standard'] = scaler
        
        self.logger.info("Applied standard (z-score) normalization")
        return normalized
    
    def min_max_scale(self, data: Union[np.ndarray, pd.DataFrame],
                     feature_range: Tuple[float, float] = (0, 1),
                     feature_names: Optional[List[str]] = None) -> Union[np.ndarray, pd.DataFrame]:
        """
        Scale data to specified range using min-max scaling.
        
        Args:
            data: Data to scale
            feature_range: Target range (min, max)
            feature_names: List of feature names (for DataFrame)
            
        Returns:
            Scaled data
        """
        if isinstance(data, pd.DataFrame):
            scaler = MinMaxScaler(feature_range=feature_range)
            normalized = pd.DataFrame(
                scaler.fit_transform(data),
                columns=data.columns,
                index=data.index
            )
            self.scalers['minmax'] = scaler
        else:
            scaler = MinMaxScaler(feature_range=feature_range)
            normalized = scaler.fit_transform(data.reshape(-1, 1)).flatten()
            self.scalers['minmax'] = scaler
        
        self.logger.info(f"Applied min-max scaling to range {feature_range}")
        return normalized
    
    def robust_normalize(self, data: Union[np.ndarray, pd.DataFrame],
                        feature_names: Optional[List[str]] = None) -> Union[np.ndarray, pd.DataFrame]:
        """
        Normalize data using robust scaling (median and IQR).
        
        Args:
            data: Data to normalize
            feature_names: List of feature names (for DataFrame)
            
        Returns:
            Normalized data
        """
        if isinstance(data, pd.DataFrame):
            scaler = RobustScaler()
            normalized = pd.DataFrame(
                scaler.fit_transform(data),
                columns=data.columns,
                index=data.index
            )
            self.scalers['robust'] = scaler
        else:
            scaler = RobustScaler()
            normalized = scaler.fit_transform(data.reshape(-1, 1)).flatten()
            self.scalers['robust'] = scaler
        
        self.logger.info("Applied robust normalization (median and IQR)")
        return normalized
    
    def log_transform(self, data: Union[np.ndarray, pd.Series],
                     offset: float = 1.0) -> Union[np.ndarray, pd.Series]:
        """
        Apply logarithmic transformation to data.
        
        Args:
            data: Data to transform
            offset: Offset to add before log (to handle zeros/negatives)
            
        Returns:
            Log-transformed data
        """
        if isinstance(data, pd.Series):
            transformed = np.log(data + offset)
        else:
            transformed = np.log(data + offset)
        
        self.logger.info("Applied logarithmic transformation")
        return transformed
    
    def box_cox_transform(self, data: np.ndarray) -> np.ndarray:
        """
        Apply Box-Cox transformation to data.
        
        Args:
            data: Data to transform (must be positive)
            
        Returns:
            Box-Cox transformed data
        """
        from scipy.stats import boxcox
        
        transformed, lambda_param = boxcox(data + 1e-6)  # Add small offset
        self.scalers['boxcox_lambda'] = lambda_param
        
        self.logger.info(f"Applied Box-Cox transformation (lambda={lambda_param:.4f})")
        return transformed
    
    def quantile_transform(self, data: Union[np.ndarray, pd.DataFrame],
                          output_distribution: str = 'uniform',
                          n_quantiles: int = 1000) -> Union[np.ndarray, pd.DataFrame]:
        """
        Transform data using quantile information.
        
        Args:
            data: Data to transform
            output_distribution: 'uniform' or 'normal'
            n_quantiles: Number of quantiles to use
            
        Returns:
            Transformed data
        """
        if isinstance(data, pd.DataFrame):
            scaler = QuantileTransformer(
                output_distribution=output_distribution,
                n_quantiles=n_quantiles
            )
            normalized = pd.DataFrame(
                scaler.fit_transform(data),
                columns=data.columns,
                index=data.index
            )
            self.scalers['quantile'] = scaler
        else:
            scaler = QuantileTransformer(
                output_distribution=output_distribution,
                n_quantiles=n_quantiles
            )
            normalized = scaler.fit_transform(data.reshape(-1, 1)).flatten()
            self.scalers['quantile'] = scaler
        
        self.logger.info(f"Applied quantile transform ({output_distribution})")
        return normalized
    
    def inverse_transform(self, data: Union[np.ndarray, pd.DataFrame],
                         scaler_name: str) -> Union[np.ndarray, pd.DataFrame]:
        """
        Inverse transform data using saved scaler.
        
        Args:
            data: Data to inverse transform
            scaler_name: Name of scaler to use
            
        Returns:
            Inverse transformed data
        """
        if scaler_name not in self.scalers:
            raise ValueError(f"Scaler {scaler_name} not found")
        
        scaler = self.scalers[scaler_name]
        
        if isinstance(data, pd.DataFrame):
            original = pd.DataFrame(
                scaler.inverse_transform(data),
                columns=data.columns,
                index=data.index
            )
        else:
            original = scaler.inverse_transform(data.reshape(-1, 1)).flatten()
        
        self.logger.info(f"Applied inverse transform using {scaler_name}")
        return original


class WellLogNormalizer:
    """Normalize well log data for consistency across wells."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize well log normalizer.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("well_log_normalizer")
        self.normalizer = DataNormalizer(logger)
    
    def normalize_curve(self, df: pd.DataFrame,
                       curve_name: str,
                       method: str = 'standard') -> pd.DataFrame:
        """
        Normalize a specific well log curve.
        
        Args:
            df: DataFrame with well log data
            curve_name: Name of curve to normalize
            method: Normalization method ('standard', 'minmax', 'robust')
            
        Returns:
            DataFrame with normalized curve
        """
        if curve_name not in df.columns:
            self.logger.warning(f"Curve {curve_name} not found")
            return df
        
        df_normalized = df.copy()
        curve_data = df[curve_name].values
        
        # Remove NaN values for normalization
        valid_mask = ~np.isnan(curve_data)
        valid_data = curve_data[valid_mask]
        
        if len(valid_data) == 0:
            self.logger.warning(f"No valid data for curve {curve_name}")
            return df
        
        # Apply normalization
        if method == 'standard':
            normalized = self.normalizer.standardize(valid_data)
        elif method == 'minmax':
            normalized = self.normalizer.min_max_scale(valid_data)
        elif method == 'robust':
            normalized = self.normalizer.robust_normalize(valid_data)
        else:
            raise ValueError(f"Unknown normalization method: {method}")
        
        # Replace normalized values
        df_normalized[f'{curve_name}_NORM'] = df_normalized[curve_name]
        df_normalized.loc[valid_mask, f'{curve_name}_NORM'] = normalized
        
        self.logger.info(f"Normalized curve {curve_name} using {method} method")
        return df_normalized
    
    def normalize_all_curves(self, df: pd.DataFrame,
                           curves_to_normalize: Optional[List[str]] = None,
                           method: str = 'standard') -> pd.DataFrame:
        """
        Normalize multiple well log curves.
        
        Args:
            df: DataFrame with well log data
            curves_to_normalize: List of curves to normalize (None for all numeric)
            method: Normalization method
            
        Returns:
            DataFrame with normalized curves
        """
        if curves_to_normalize is None:
            # Select numeric columns
            curves_to_normalize = df.select_dtypes(include=[np.number]).columns.tolist()
        
        df_normalized = df.copy()
        
        for curve in curves_to_normalize:
            df_normalized = self.normalize_curve(df_normalized, curve, method)
        
        self.logger.info(f"Normalized {len(curves_to_normalize)} curves")
        return df_normalized
    
    def depth_normalize(self, df: pd.DataFrame,
                       depth_col: str = 'DEPT',
                       target_depth_range: Optional[Tuple[float, float]] = None) -> pd.DataFrame:
        """
        Normalize depth sampling across wells.
        
        Args:
            df: DataFrame with well log data
            depth_col: Depth column name
            target_depth_range: Target depth range (min, max)
            
        Returns:
            DataFrame with normalized depth sampling
        """
        if depth_col not in df.columns:
            self.logger.warning(f"Depth column {depth_col} not found")
            return df
        
        df_normalized = df.copy()
        
        if target_depth_range is None:
            target_depth_range = (df[depth_col].min(), df[depth_col].max())
        
        # Filter to target depth range
        mask = (df[depth_col] >= target_depth_range[0]) & (df[depth_col] <= target_depth_range[1])
        df_normalized = df_normalized[mask].copy()
        
        # Resample to regular depth interval (0.5m)
        depth_min, depth_max = target_depth_range
        new_depth = np.arange(depth_min, depth_max + 0.5, 0.5)
        
        # Interpolate curves to new depth
        numeric_cols = df_normalized.select_dtypes(include=[np.number]).columns.tolist()
        if depth_col in numeric_cols:
            numeric_cols.remove(depth_col)
        
        resampled_data = {'DEPT': new_depth}
        
        for col in numeric_cols:
            if col in df_normalized.columns:
                valid_mask = ~np.isnan(df_normalized[col])
                if np.sum(valid_mask) > 1:
                    from scipy.interpolate import interp1d
                    f = interp1d(df_normalized.loc[valid_mask, depth_col],
                               df_normalized.loc[valid_mask, col],
                               kind='linear',
                               fill_value='extrapolate')
                    resampled_data[col] = f(new_depth)
                else:
                    resampled_data[col] = np.nan
        
        df_normalized = pd.DataFrame(resampled_data)
        
        self.logger.info(f"Normalized depth sampling to {len(new_depth)} samples")
        return df_normalized


class SeismicNormalizer:
    """Normalize seismic data for attribute extraction and ML."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize seismic normalizer.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("seismic_normalizer")
        self.normalizer = DataNormalizer(logger)
    
    def trace_normalize(self, data: np.ndarray,
                      method: str = 'rms') -> np.ndarray:
        """
        Normalize seismic traces.
        
        Args:
            data: 2D seismic data (traces, samples)
            method: Normalization method ('rms', 'peak', 'mean')
            
        Returns:
            Normalized seismic data
        """
        normalized = np.zeros_like(data)
        
        for i in range(data.shape[0]):
            trace = data[i, :]
            
            if method == 'rms':
                scale = np.sqrt(np.mean(trace**2))
            elif method == 'peak':
                scale = np.max(np.abs(trace))
            elif method == 'mean':
                scale = np.mean(np.abs(trace))
            else:
                raise ValueError(f"Unknown method: {method}")
            
            if scale > 0:
                normalized[i, :] = trace / scale
            else:
                normalized[i, :] = trace
        
        self.logger.info(f"Normalized {data.shape[0]} traces using {method} method")
        return normalized
    
    def frequency_normalize(self, data: np.ndarray,
                          sample_rate: float) -> np.ndarray:
        """
        Normalize seismic data in frequency domain.
        
        Args:
            data: 2D seismic data
            sample_rate: Sample rate in Hz
            
        Returns:
            Frequency-normalized seismic data
        """
        # Apply spectral whitening
        from scipy.signal import welch
        
        normalized = np.zeros_like(data)
        
        for i in range(data.shape[0]):
            trace = data[i, :]
            
            # Compute power spectral density
            freqs, psd = welch(trace, fs=sample_rate)
            
            # Apply whitening (flatten spectrum)
            whitening_filter = 1.0 / (np.sqrt(psd) + 1e-10)
            
            # Apply filter in frequency domain
            fft_trace = np.fft.fft(trace)
            whitened_fft = fft_trace * whitening_filter
            normalized[i, :] = np.real(np.fft.ifft(whitened_fft))
        
        self.logger.info("Applied frequency normalization (spectral whitening)")
        return normalized
    
    def amplitude_balance(self, data: np.ndarray,
                        window_size: int = 50) -> np.ndarray:
        """
        Balance amplitudes across seismic data.
        
        Args:
            data: 2D seismic data
            window_size: Window size for amplitude balancing
            
        Returns:
            Amplitude-balanced seismic data
        """
        balanced = np.zeros_like(data)
        
        for i in range(data.shape[0]):
            trace = data[i, :]
            
            # Calculate running RMS
            rms = np.zeros_like(trace)
            for j in range(len(trace)):
                start = max(0, j - window_size // 2)
                end = min(len(trace), j + window_size // 2)
                rms[j] = np.sqrt(np.mean(trace[start:end]**2))
            
            # Normalize by RMS
            rms[rms == 0] = 1  # Avoid division by zero
            balanced[i, :] = trace / rms
        
        self.logger.info("Applied amplitude balancing")
        return balanced


class GravityNormalizer:
    """Normalize gravity anomaly data."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize gravity normalizer.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("gravity_normalizer")
        self.normalizer = DataNormalizer(logger)
    
    def remove_regional_field(self, data: np.ndarray,
                             method: str = 'polynomial',
                             degree: int = 2) -> Tuple[np.ndarray, np.ndarray]:
        """
        Remove regional gravity field to isolate anomalies.
        
        Args:
            data: 2D gravity data
            method: Method for regional field ('polynomial', 'mean')
            degree: Polynomial degree
            
        Returns:
            Tuple of (residual_anomaly, regional_field)
        """
        ny, nx = data.shape
        
        if method == 'mean':
            regional = np.full_like(data, np.nanmean(data))
            residual = data - regional
            
        elif method == 'polynomial':
            # Fit polynomial surface
            y, x = np.mgrid[:ny, :nx]
            
            # Flatten for fitting
            x_flat = x.flatten()
            y_flat = y.flatten()
            data_flat = data.flatten()
            
            # Remove NaN values
            mask = ~np.isnan(data_flat)
            x_valid = x_flat[mask]
            y_valid = y_flat[mask]
            data_valid = data_flat[mask]
            
            # Fit polynomial
            coeffs = np.polyfit(x_valid, y_valid, data_valid, degree)
            
            # Create regional field
            regional = np.zeros_like(data)
            for i, coeff in enumerate(coeffs):
                regional += coeff * (x**i) * (y**(degree-i))
            
            residual = data - regional
        
        else:
            raise ValueError(f"Unknown method: {method}")
        
        self.logger.info(f"Removed regional field using {method} method")
        return residual, regional
    
    def normalize_anomalies(self, data: np.ndarray,
                           method: str = 'standard') -> np.ndarray:
        """
        Normalize gravity anomalies.
        
        Args:
            data: Gravity anomaly data
            method: Normalization method
            
        Returns:
            Normalized anomalies
        """
        valid_data = data[~np.isnan(data)]
        
        if method == 'standard':
            normalized = (data - np.mean(valid_data)) / np.std(valid_data)
        elif method == 'minmax':
            normalized = (data - np.min(valid_data)) / (np.max(valid_data) - np.min(valid_data))
        else:
            raise ValueError(f"Unknown method: {method}")
        
        self.logger.info(f"Normalized gravity anomalies using {method} method")
        return normalized


class MultiModalNormalizer:
    """Normalize multiple data modalities for integration."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize multi-modal normalizer.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("multi_modal_normalizer")
        self.well_normalizer = WellLogNormalizer(logger)
        self.seismic_normalizer = SeismicNormalizer(logger)
        self.gravity_normalizer = GravityNormalizer(logger)
    
    def normalize_dataset(self, data_dict: Dict[str, Union[pd.DataFrame, np.ndarray, xr.Dataset]],
                         data_type: str,
                         method: str = 'standard') -> Dict[str, Union[pd.DataFrame, np.ndarray, xr.Dataset]]:
        """
        Normalize a dataset based on its type.
        
        Args:
            data_dict: Dictionary of data to normalize
            data_type: Type of data ('well_logs', 'seismic', 'gravity')
            method: Normalization method
            
        Returns:
            Dictionary of normalized data
        """
        normalized_dict = {}
        
        if data_type == 'well_logs':
            for name, df in data_dict.items():
                if isinstance(df, pd.DataFrame):
                    normalized_dict[name] = self.well_normalizer.normalize_all_curves(df, method=method)
        
        elif data_type == 'seismic':
            for name, data in data_dict.items():
                if isinstance(data, np.ndarray):
                    normalized_dict[name] = self.seismic_normalizer.trace_normalize(data, method=method)
        
        elif data_type == 'gravity':
            for name, data in data_dict.items():
                if isinstance(data, np.ndarray):
                    residual, _ = self.gravity_normalizer.remove_regional_field(data)
                    normalized_dict[name] = self.gravity_normalizer.normalize_anomalies(residual, method)
        
        else:
            self.logger.warning(f"Unknown data type: {data_type}")
            return data_dict
        
        self.logger.info(f"Normalized {len(normalized_dict)} {data_type} datasets")
        return normalized_dict
