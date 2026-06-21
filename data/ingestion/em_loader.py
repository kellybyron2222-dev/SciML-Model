"""
Electromagnetic (EM) data loader for Western Canada subsurface characterization.
Supports airborne EM surveys and ground-based EM measurements.
"""

import numpy as np
import pandas as pd
import xarray as xr
import rasterio
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import re
from datetime import datetime

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.coordinates import CoordinateTransformer, RegionalBounds
from utils.file_io import FileManager, DataLoader, DataSaver, CacheManager
from utils.logging import SciMLLogger


class EMLoader:
    """Load and process electromagnetic (EM) data."""
    
    # Known EM data sources for Western Canada
    EM_SOURCES = {
        'gsc_airborne_em': {
            'name': 'GSC Airborne EM Surveys',
            'description': 'Airborne electromagnetic survey data from GSC'
        },
        'provincial_em': {
            'name': 'Provincial EM Datasets',
            'description': 'Provincial electromagnetic surveys'
        }
    }
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize EM loader.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("em_loader")
        self.file_manager = FileManager()
        self.cache_manager = CacheManager()
        self.coord_transformer = CoordinateTransformer()
    
    def load_em_csv(self, file_path: str,
                   lat_col: str = 'latitude',
                   lon_col: str = 'longitude',
                   conductivity_col: str = 'conductivity',
                   depth_col: Optional[str] = None) -> pd.DataFrame:
        """
        Load EM point data from CSV file.
        
        Args:
            file_path: Path to CSV file
            lat_col: Name of latitude column
            lon_col: Name of longitude column
            conductivity_col: Name of conductivity column
            depth_col: Name of depth column (optional)
            
        Returns:
            DataFrame with EM point data
        """
        try:
            df = pd.read_csv(file_path)
            
            # Standardize column names
            column_mapping = {}
            for col in df.columns:
                col_lower = col.lower()
                if 'lat' in col_lower and lat_col not in df.columns:
                    column_mapping[col] = lat_col
                elif 'lon' in col_lower and lon_col not in df.columns:
                    column_mapping[col] = lon_col
                elif 'cond' in col_lower and conductivity_col not in df.columns:
                    column_mapping[col] = conductivity_col
                elif 'depth' in col_lower and depth_col and depth_col not in df.columns:
                    column_mapping[col] = depth_col
            
            if column_mapping:
                df = df.rename(columns=column_mapping)
            
            # Validate required columns
            required_cols = [lat_col, lon_col, conductivity_col]
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")
            
            self.logger.info(f"Loaded EM CSV: {file_path}")
            self.logger.info(f"Points: {len(df)}, Conductivity range: [{df[conductivity_col].min()}, {df[conductivity_col].max()}]")
            return df
            
        except Exception as e:
            self.logger.error(f"Error loading EM CSV {file_path}: {str(e)}")
            raise
    
    def load_em_geotiff(self, file_path: str) -> Tuple[np.ndarray, Dict]:
        """
        Load EM data from GeoTIFF file.
        
        Args:
            file_path: Path to GeoTIFF file
            
        Returns:
            Tuple of (data array, metadata dict)
        """
        try:
            with rasterio.open(file_path) as src:
                data = src.read(1)
                metadata = {
                    'transform': src.transform,
                    'crs': src.crs,
                    'bounds': src.bounds,
                    'width': src.width,
                    'height': src.height,
                    'nodata': src.nodata,
                    'data_type': str(data.dtype)
                }
            self.logger.info(f"Loaded EM GeoTIFF: {file_path}")
            self.logger.info(f"Data shape: {data.shape}, Range: [{np.nanmin(data)}, {np.nanmax(data)}]")
            return data, metadata
        except Exception as e:
            self.logger.error(f"Error loading EM GeoTIFF {file_path}: {str(e)}")
            raise
    
    def conductivity_to_resistivity(self, conductivity: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Convert conductivity to resistivity.
        
        Args:
            conductivity: Conductivity value(s) in mS/m
            
        Returns:
            Resistivity value(s) in ohm-m
        """
        return 1000.0 / conductivity
    
    def resistivity_to_conductivity(self, resistivity: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """
        Convert resistivity to conductivity.
        
        Args:
            resistivity: Resistivity value(s) in ohm-m
            
        Returns:
            Conductivity value(s) in mS/m
        """
        return 1000.0 / resistivity
    
    def em_to_xarray(self, data: np.ndarray,
                    metadata: Dict,
                    data_type: str = 'conductivity') -> xr.Dataset:
        """
        Convert EM raster data to xarray Dataset.
        
        Args:
            data: 2D EM data array
            metadata: Metadata dictionary from rasterio
            data_type: Type of EM data ('conductivity', 'resistivity')
            
        Returns:
            xarray Dataset
        """
        # Extract coordinates from transform
        transform = metadata['transform']
        width = metadata['width']
        height = metadata['height']
        
        # Create coordinate arrays
        x_coords = np.arange(width) * transform.a + transform.c
        y_coords = np.arange(height) * transform.e + transform.f
        
        # Create dataset
        ds = xr.Dataset(
            {data_type: (['y', 'x'], data)},
            coords={
                'x': x_coords,
                'y': y_coords,
                'crs': str(metadata['crs'])
            }
        )
        
        return ds
    
    def calculate_apparent_resistivity(self, conductivity: np.ndarray,
                                      frequency: float = 1000.0) -> np.ndarray:
        """
        Calculate apparent resistivity from conductivity.
        
        Args:
            conductivity: Conductivity array in mS/m
            frequency: Frequency in Hz
            
        Returns:
            Apparent resistivity array in ohm-m
        """
        resistivity = self.conductivity_to_resistivity(conductivity)
        # Simple apparent resistivity calculation
        # In practice, this would depend on the specific EM system and geometry
        return resistivity
    
    def invert_em_data(self, conductivity: np.ndarray,
                      method: str = 'simple') -> np.ndarray:
        """
        Perform simple EM inversion to estimate subsurface properties.
        
        Args:
            conductivity: Conductivity data array
            method: Inversion method ('simple', 'smooth')
            
        Returns:
            Inverted conductivity/resistivity model
        """
        if method == 'simple':
            # Simple 1D inversion approximation
            # Convert to resistivity for better visualization
            resistivity = self.conductivity_to_resistivity(conductivity)
            
            # Apply log transform for better dynamic range
            log_resistivity = np.log10(resistivity)
            
            # Simple smoothing
            from scipy.ndimage import gaussian_filter
            smoothed_log_res = gaussian_filter(log_resistivity, sigma=1.0)
            
            # Convert back
            inverted_resistivity = 10 ** smoothed_log_res
            inverted_conductivity = self.resistivity_to_conductivity(inverted_resistivity)
            
            return inverted_conductivity
            
        elif method == 'smooth':
            # More sophisticated smoothing inversion
            from scipy.ndimage import gaussian_filter
            smoothed_conductivity = gaussian_filter(conductivity, sigma=2.0)
            return smoothed_conductivity
        
        else:
            raise ValueError(f"Unknown inversion method: {method}")
    
    def interpolate_em_data(self, df: pd.DataFrame,
                          grid_resolution: float = 0.01,
                          method: str = 'linear',
                          value_col: str = 'conductivity') -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Interpolate EM point data to regular grid.
        
        Args:
            df: DataFrame with point data (lat, lon, value)
            grid_resolution: Grid resolution in degrees
            method: Interpolation method ('linear', 'cubic', 'nearest')
            value_col: Column name for EM values
            
        Returns:
            Tuple of (grid_data, x_coords, y_coords)
        """
        from scipy.interpolate import griddata
        
        # Extract coordinates and values
        points = df[['longitude', 'latitude']].values
        values = df[value_col].values
        
        # Remove NaN values
        mask = ~np.isnan(values)
        points = points[mask]
        values = values[mask]
        
        # Create grid
        lon_min, lon_max = df['longitude'].min(), df['longitude'].max()
        lat_min, lat_max = df['latitude'].min(), df['latitude'].max()
        
        x_coords = np.arange(lon_min, lon_max + grid_resolution, grid_resolution)
        y_coords = np.arange(lat_min, lat_max + grid_resolution, grid_resolution)
        xx, yy = np.meshgrid(x_coords, y_coords)
        
        # Interpolate
        grid_points = np.column_stack([xx.ravel(), yy.ravel()])
        grid_values = griddata(points, values, grid_points, method=method)
        grid_data = grid_values.reshape(xx.shape)
        
        self.logger.info(f"Interpolated {len(df)} EM points to grid: {grid_data.shape}")
        return grid_data, x_coords, y_coords
    
    def filter_by_region(self, data: np.ndarray,
                        metadata: Dict,
                        region: str = "alberta") -> Tuple[np.ndarray, Dict]:
        """
        Filter EM data to regional bounds.
        
        Args:
            data: 2D EM data array
            metadata: Metadata dictionary
            region: Region name
            
        Returns:
            Tuple of (filtered data, updated metadata)
        """
        bounds = RegionalBounds.get_bounds(region)
        lat_min, lat_max, lon_min, lon_max = bounds
        
        # Convert bounds to data coordinates
        transform = metadata['transform']
        
        # Calculate pixel indices for bounds
        col_start = int((lon_min - transform.c) / transform.a)
        col_end = int((lon_max - transform.c) / transform.a)
        row_start = int((lat_max - transform.f) / transform.e)
        row_end = int((lat_min - transform.f) / transform.e)
        
        # Ensure indices are within bounds
        col_start = max(0, col_start)
        col_end = min(data.shape[1], col_end)
        row_start = max(0, row_start)
        row_end = min(data.shape[0], row_end)
        
        # Slice data
        filtered_data = data[row_start:row_end, col_start:col_end]
        
        # Update metadata
        updated_metadata = metadata.copy()
        updated_metadata['bounds'] = (lon_min, lat_min, lon_max, lat_max)
        updated_metadata['width'] = filtered_data.shape[1]
        updated_metadata['height'] = filtered_data.shape[0]
        
        # Update transform
        new_transform = rasterio.Affine.translation(
            col_start * transform.a, row_start * transform.e
        ) * transform
        updated_metadata['transform'] = new_transform
        
        self.logger.info(f"Filtered to {region}: {filtered_data.shape}")
        return filtered_data, updated_metadata
    
    def load_em_directory(self, directory: str,
                         pattern: str = "*.csv",
                         recursive: bool = True) -> Dict[str, Dict]:
        """
        Load all EM files from a directory.
        
        Args:
            directory: Directory path
            pattern: File pattern to match
            recursive: Search subdirectories
            
        Returns:
            Dictionary mapping file paths to EM data
        """
        em_data = {}
        dir_path = Path(directory)
        
        if recursive:
            em_files = list(dir_path.rglob(pattern))
        else:
            em_files = list(dir_path.glob(pattern))
        
        self.logger.info(f"Found {len(em_files)} EM files in {directory}")
        
        for em_file in em_files:
            try:
                if em_file.suffix == '.csv':
                    df = self.load_em_csv(str(em_file))
                    
                    em_data[str(em_file)] = {
                        'metadata': {'format': 'csv'},
                        'data': df,
                        'format': 'csv'
                    }
                elif em_file.suffix in ['.tif', '.tiff']:
                    data, metadata = self.load_em_geotiff(str(em_file))
                    data_xr = self.em_to_xarray(data, metadata)
                    
                    em_data[str(em_file)] = {
                        'metadata': metadata,
                        'data': data,
                        'data_xarray': data_xr,
                        'format': 'geotiff'
                    }
                
            except Exception as e:
                self.logger.error(f"Error processing {em_file}: {str(e)}")
                continue
        
        self.logger.info(f"Successfully loaded {len(em_data)} EM files")
        return em_data
    
    def save_em_data(self, em_data: Dict[str, Dict],
                    output_dir: str,
                    format: str = "netcdf") -> None:
        """
        Save EM data to disk.
        
        Args:
            em_data: Dictionary of EM data
            output_dir: Output directory
            format: Output format (netcdf, geotiff, csv)
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for file_path, em in em_data.items():
            original_name = Path(file_path).stem
            output_file = output_path / f"{original_name}"
            
            if format == "netcdf":
                if em['format'] == 'geotiff':
                    output_file = output_file.with_suffix('.nc')
                    DataSaver.save_netcdf(em['data_xarray'], str(output_file))
                else:
                    self.logger.warning(f"Cannot convert CSV to NetCDF directly: {file_path}")
                    
            elif format == "geotiff":
                if em['format'] == 'geotiff':
                    output_file = output_file.with_suffix('.tif')
                    DataSaver.save_geotiff(
                        em['data'],
                        em['metadata']['transform'],
                        str(em['metadata']['crs']),
                        str(output_file)
                    )
                else:
                    # Interpolate CSV to grid and save as GeoTIFF
                    grid_data, x_coords, y_coords = self.interpolate_em_data(em['data'])
                    
                    # Create transform
                    transform = rasterio.Affine.translation(x_coords[0], y_coords[0])
                    transform = transform * rasterio.Affine.scale(
                        x_coords[1] - x_coords[0] if len(x_coords) > 1 else 1,
                        y_coords[1] - y_coords[0] if len(y_coords) > 1 else 1
                    )
                    
                    output_file = output_file.with_suffix('.tif')
                    DataSaver.save_geotiff(grid_data, transform, 'EPSG:4326', str(output_file))
                    
            elif format == "csv":
                if em['format'] == 'csv':
                    output_file = output_file.with_suffix('.csv')
                    DataSaver.save_csv(em['data'], str(output_file), index=False)
                else:
                    self.logger.warning(f"Cannot convert GeoTIFF to CSV directly: {file_path}")
        
        self.logger.info(f"Saved {len(em_data)} EM files to {output_dir}")


class EMDatabase:
    """Database interface for EM data."""
    
    def __init__(self, data_dir: str = "data/processed/em",
                 logger: Optional[SciMLLogger] = None):
        """
        Initialize EM database.
        
        Args:
            data_dir: Directory containing processed EM data
            logger: Logger instance
        """
        self.data_dir = Path(data_dir)
        self.logger = logger or SciMLLogger("em_database")
        self.file_manager = FileManager()
        self.em_index = {}
        self._build_index()
    
    def _build_index(self) -> None:
        """Build index of available EM datasets."""
        if not self.data_dir.exists():
            self.logger.warning(f"Data directory does not exist: {self.data_dir}")
            return
        
        for em_file in self.data_dir.glob("*.nc"):
            dataset_name = em_file.stem
            self.em_index[dataset_name] = {
                'file_path': str(em_file),
                'file_size': em_file.stat().st_size,
                'modified_time': datetime.fromtimestamp(em_file.stat().st_mtime),
                'format': 'netcdf'
            }
        
        for em_file in self.data_dir.glob("*.tif"):
            dataset_name = em_file.stem
            if dataset_name not in self.em_index:
                self.em_index[dataset_name] = {
                    'file_path': str(em_file),
                    'file_size': em_file.stat().st_size,
                    'modified_time': datetime.fromtimestamp(em_file.stat().st_mtime),
                    'format': 'geotiff'
                }
        
        self.logger.info(f"Built index with {len(self.em_index)} EM datasets")
    
    def get_dataset_list(self) -> List[str]:
        """
        Get list of available EM datasets.
        
        Returns:
            List of dataset names
        """
        return list(self.em_index.keys())
    
    def load_dataset(self, dataset_name: str) -> xr.Dataset:
        """
        Load EM dataset by name.
        
        Args:
            dataset_name: Name of EM dataset
            
        Returns:
            xarray Dataset with EM data
        """
        if dataset_name not in self.em_index:
            raise ValueError(f"EM dataset not found: {dataset_name}")
        
        dataset_info = self.em_index[dataset_name]
        file_path = dataset_info['file_path']
        
        if dataset_info['format'] == 'netcdf':
            return DataLoader.load_netcdf(file_path)
        elif dataset_info['format'] == 'geotiff':
            data, metadata = DataLoader.load_geotiff(file_path)
            loader = EMLoader(self.logger)
            return loader.em_to_xarray(data, metadata)
        else:
            raise ValueError(f"Unsupported format: {dataset_info['format']}")
    
    def get_statistics(self) -> Dict:
        """
        Get database statistics.
        
        Returns:
            Dictionary of statistics
        """
        return {
            'total_datasets': len(self.em_index),
            'total_size_mb': sum(d['file_size'] for d in self.em_index.values()) / (1024**2),
            'dataset_names': list(self.em_index.keys())
        }


def load_em_data(data_dir: str,
                region: str = "alberta",
                logger: Optional[SciMLLogger] = None) -> EMDatabase:
    """
    Convenience function to load EM data.
    
    Args:
        data_dir: Directory containing EM files
        region: Region to filter by
        logger: Logger instance
        
    Returns:
        EMDatabase instance
    """
    loader = EMLoader(logger)
    
    # Load all EM files
    em_data = loader.load_em_directory(data_dir)
    
    # Process and save
    processed_dir = f"data/processed/em/{region}"
    loader.save_em_data(em_data, processed_dir, format="netcdf")
    
    # Create database
    return EMDatabase(processed_dir, logger)
