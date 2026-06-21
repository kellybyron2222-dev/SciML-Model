"""
Gravity data loader for Western Canada subsurface characterization.
Supports gravity anomaly data from Canada Gravimetric Database and GSC gravity maps.
"""

import numpy as np
import pandas as pd
import xarray as xr
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import requests
from datetime import datetime

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.coordinates import CoordinateTransformer, RegionalBounds
from utils.file_io import FileManager, DataLoader, DataSaver, CacheManager
from utils.logging import SciMLLogger


class GravityLoader:
    """Load and process gravity anomaly data."""
    
    # Known gravity data sources for Western Canada
    GRAVITY_SOURCES = {
        'canada_gravimetric': {
            'name': 'Canada Gravimetric Database',
            'url': 'https://www.nrcan.gc.ca/science-data/data-science/geoscience/geophysics/gravity/10949',
            'description': 'National gravity database with point measurements'
        },
        'gsc_gravity_maps': {
            'name': 'GSC Gravity Maps',
            'url': 'https://open.canada.ca/data/en/dataset',
            'description': 'Regional gravity anomaly maps'
        }
    }
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize gravity loader.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("gravity_loader")
        self.file_manager = FileManager()
        self.cache_manager = CacheManager()
        self.coord_transformer = CoordinateTransformer()
    
    def load_gravity_geotiff(self, file_path: str) -> Tuple[np.ndarray, Dict]:
        """
        Load gravity data from GeoTIFF file.
        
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
            self.logger.info(f"Loaded gravity GeoTIFF: {file_path}")
            self.logger.info(f"Data shape: {data.shape}, Range: [{np.nanmin(data)}, {np.nanmax(data)}]")
            return data, metadata
        except Exception as e:
            self.logger.error(f"Error loading gravity GeoTIFF {file_path}: {str(e)}")
            raise
    
    def load_gravity_csv(self, file_path: str,
                        lat_col: str = 'latitude',
                        lon_col: str = 'longitude',
                        value_col: str = 'gravity') -> pd.DataFrame:
        """
        Load gravity point data from CSV file.
        
        Args:
            file_path: Path to CSV file
            lat_col: Name of latitude column
            lon_col: Name of longitude column
            value_col: Name of gravity value column
            
        Returns:
            DataFrame with gravity point data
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
                elif 'grav' in col_lower and value_col not in df.columns:
                    column_mapping[col] = value_col
            
            if column_mapping:
                df = df.rename(columns=column_mapping)
            
            # Validate required columns
            required_cols = [lat_col, lon_col, value_col]
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                raise ValueError(f"Missing required columns: {missing_cols}")
            
            self.logger.info(f"Loaded gravity CSV: {file_path}")
            self.logger.info(f"Points: {len(df)}, Range: [{df[value_col].min()}, {df[value_col].max()}]")
            return df
            
        except Exception as e:
            self.logger.error(f"Error loading gravity CSV {file_path}: {str(e)}")
            raise
    
    def gravity_to_xarray(self, data: np.ndarray,
                        metadata: Dict) -> xr.Dataset:
        """
        Convert gravity raster data to xarray Dataset.
        
        Args:
            data: 2D gravity data array
            metadata: Metadata dictionary from rasterio
            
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
            {'gravity_anomaly': (['y', 'x'], data)},
            coords={
                'x': x_coords,
                'y': y_coords,
                'crs': str(metadata['crs'])
            }
        )
        
        return ds
    
    def calculate_regional_correction(self, data: np.ndarray,
                                    method: str = 'polynomial',
                                    degree: int = 2) -> Tuple[np.ndarray, np.ndarray]:
        """
        Calculate and remove regional gravity field.
        
        Args:
            data: 2D gravity data array
            method: Method for regional correction ('polynomial', 'mean')
            degree: Polynomial degree for polynomial method
            
        Returns:
            Tuple of (regional_field, residual_anomaly)
        """
        if method == 'mean':
            regional_field = np.nanmean(data)
            residual = data - regional_field
            regional_field = np.full_like(data, regional_field)
            
        elif method == 'polynomial':
            # Fit polynomial surface
            ny, nx = data.shape
            y, x = np.mgrid[:ny, :nx]
            
            # Flatten arrays for fitting
            x_flat = x.flatten()
            y_flat = y.flatten()
            data_flat = data.flatten()
            
            # Remove NaN values for fitting
            mask = ~np.isnan(data_flat)
            x_valid = x_flat[mask]
            y_valid = y_flat[mask]
            data_valid = data_flat[mask]
            
            # Fit polynomial
            coeffs = np.polyfit(x_valid, y_valid, data_valid, degree)
            
            # Create regional field
            regional_field = np.zeros_like(data)
            for i, coeff in enumerate(coeffs):
                regional_field += coeff * (x**i) * (y**(degree-i))
            
            residual = data - regional_field
            
        else:
            raise ValueError(f"Unknown regional correction method: {method}")
        
        self.logger.info(f"Applied regional correction using {method} method")
        return regional_field, residual
    
    def interpolate_gravity(self, df: pd.DataFrame,
                            grid_resolution: float = 0.01,
                            method: str = 'linear') -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Interpolate gravity point data to regular grid.
        
        Args:
            df: DataFrame with point data (lat, lon, value)
            grid_resolution: Grid resolution in degrees
            method: Interpolation method ('linear', 'cubic', 'nearest')
            
        Returns:
            Tuple of (grid_data, x_coords, y_coords)
        """
        from scipy.interpolate import griddata
        
        # Extract coordinates and values
        points = df[['longitude', 'latitude']].values
        values = df['gravity'].values
        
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
        
        self.logger.info(f"Interpolated {len(df)} points to grid: {grid_data.shape}")
        return grid_data, x_coords, y_coords
    
    def filter_by_region(self, data: np.ndarray,
                        metadata: Dict,
                        region: str = "alberta") -> Tuple[np.ndarray, Dict]:
        """
        Filter gravity data to regional bounds.
        
        Args:
            data: 2D gravity data array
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
    
    def load_gravity_directory(self, directory: str,
                              pattern: str = "*.tif",
                              recursive: bool = True) -> Dict[str, Dict]:
        """
        Load all gravity files from a directory.
        
        Args:
            directory: Directory path
            pattern: File pattern to match
            recursive: Search subdirectories
            
        Returns:
            Dictionary mapping file paths to gravity data
        """
        gravity_data = {}
        dir_path = Path(directory)
        
        if recursive:
            gravity_files = list(dir_path.rglob(pattern))
        else:
            gravity_files = list(dir_path.glob(pattern))
        
        self.logger.info(f"Found {len(gravity_files)} gravity files in {directory}")
        
        for gravity_file in gravity_files:
            try:
                if gravity_file.suffix in ['.tif', '.tiff']:
                    data, metadata = self.load_gravity_geotiff(str(gravity_file))
                    data_xr = self.gravity_to_xarray(data, metadata)
                    
                    gravity_data[str(gravity_file)] = {
                        'metadata': metadata,
                        'data': data,
                        'data_xarray': data_xr,
                        'format': 'geotiff'
                    }
                elif gravity_file.suffix == '.csv':
                    df = self.load_gravity_csv(str(gravity_file))
                    
                    gravity_data[str(gravity_file)] = {
                        'metadata': {'format': 'csv'},
                        'data': df,
                        'format': 'csv'
                    }
                
            except Exception as e:
                self.logger.error(f"Error processing {gravity_file}: {str(e)}")
                continue
        
        self.logger.info(f"Successfully loaded {len(gravity_data)} gravity files")
        return gravity_data
    
    def save_gravity_data(self, gravity_data: Dict[str, Dict],
                         output_dir: str,
                         format: str = "netcdf") -> None:
        """
        Save gravity data to disk.
        
        Args:
            gravity_data: Dictionary of gravity data
            output_dir: Output directory
            format: Output format (netcdf, geotiff, csv)
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for file_path, gravity in gravity_data.items():
            original_name = Path(file_path).stem
            output_file = output_path / f"{original_name}"
            
            if format == "netcdf":
                if gravity['format'] == 'geotiff':
                    output_file = output_file.with_suffix('.nc')
                    DataSaver.save_netcdf(gravity['data_xarray'], str(output_file))
                else:
                    self.logger.warning(f"Cannot convert CSV to NetCDF directly: {file_path}")
                    
            elif format == "geotiff":
                if gravity['format'] == 'geotiff':
                    output_file = output_file.with_suffix('.tif')
                    DataSaver.save_geotiff(
                        gravity['data'],
                        gravity['metadata']['transform'],
                        str(gravity['metadata']['crs']),
                        str(output_file)
                    )
                else:
                    # Interpolate CSV to grid and save as GeoTIFF
                    grid_data, x_coords, y_coords = self.interpolate_gravity(gravity['data'])
                    
                    # Create transform
                    transform = rasterio.Affine.translation(x_coords[0], y_coords[0])
                    transform = transform * rasterio.Affine.scale(
                        x_coords[1] - x_coords[0] if len(x_coords) > 1 else 1,
                        y_coords[1] - y_coords[0] if len(y_coords) > 1 else 1
                    )
                    
                    output_file = output_file.with_suffix('.tif')
                    DataSaver.save_geotiff(grid_data, transform, 'EPSG:4326', str(output_file))
                    
            elif format == "csv":
                if gravity['format'] == 'csv':
                    output_file = output_file.with_suffix('.csv')
                    DataSaver.save_csv(gravity['data'], str(output_file), index=False)
                else:
                    self.logger.warning(f"Cannot convert GeoTIFF to CSV directly: {file_path}")
        
        self.logger.info(f"Saved {len(gravity_data)} gravity files to {output_dir}")


class GravityDatabase:
    """Database interface for gravity data."""
    
    def __init__(self, data_dir: str = "data/processed/gravity",
                 logger: Optional[SciMLLogger] = None):
        """
        Initialize gravity database.
        
        Args:
            data_dir: Directory containing processed gravity data
            logger: Logger instance
        """
        self.data_dir = Path(data_dir)
        self.logger = logger or SciMLLogger("gravity_database")
        self.file_manager = FileManager()
        self.gravity_index = {}
        self._build_index()
    
    def _build_index(self) -> None:
        """Build index of available gravity datasets."""
        if not self.data_dir.exists():
            self.logger.warning(f"Data directory does not exist: {self.data_dir}")
            return
        
        for gravity_file in self.data_dir.glob("*.nc"):
            dataset_name = gravity_file.stem
            self.gravity_index[dataset_name] = {
                'file_path': str(gravity_file),
                'file_size': gravity_file.stat().st_size,
                'modified_time': datetime.fromtimestamp(gravity_file.stat().st_mtime),
                'format': 'netcdf'
            }
        
        for gravity_file in self.data_dir.glob("*.tif"):
            dataset_name = gravity_file.stem
            if dataset_name not in self.gravity_index:
                self.gravity_index[dataset_name] = {
                    'file_path': str(gravity_file),
                    'file_size': gravity_file.stat().st_size,
                    'modified_time': datetime.fromtimestamp(gravity_file.stat().st_mtime),
                    'format': 'geotiff'
                }
        
        self.logger.info(f"Built index with {len(self.gravity_index)} gravity datasets")
    
    def get_dataset_list(self) -> List[str]:
        """
        Get list of available gravity datasets.
        
        Returns:
            List of dataset names
        """
        return list(self.gravity_index.keys())
    
    def load_dataset(self, dataset_name: str) -> xr.Dataset:
        """
        Load gravity dataset by name.
        
        Args:
            dataset_name: Name of gravity dataset
            
        Returns:
            xarray Dataset with gravity data
        """
        if dataset_name not in self.gravity_index:
            raise ValueError(f"Gravity dataset not found: {dataset_name}")
        
        dataset_info = self.gravity_index[dataset_name]
        file_path = dataset_info['file_path']
        
        if dataset_info['format'] == 'netcdf':
            return DataLoader.load_netcdf(file_path)
        elif dataset_info['format'] == 'geotiff':
            data, metadata = DataLoader.load_geotiff(file_path)
            loader = GravityLoader(self.logger)
            return loader.gravity_to_xarray(data, metadata)
        else:
            raise ValueError(f"Unsupported format: {dataset_info['format']}")
    
    def get_statistics(self) -> Dict:
        """
        Get database statistics.
        
        Returns:
            Dictionary of statistics
        """
        return {
            'total_datasets': len(self.gravity_index),
            'total_size_mb': sum(d['file_size'] for d in self.gravity_index.values()) / (1024**2),
            'dataset_names': list(self.gravity_index.keys())
        }


def load_gravity_data(data_dir: str,
                     region: str = "alberta",
                     logger: Optional[SciMLLogger] = None) -> GravityDatabase:
    """
    Convenience function to load gravity data.
    
    Args:
        data_dir: Directory containing gravity files
        region: Region to filter by
        logger: Logger instance
        
    Returns:
        GravityDatabase instance
    """
    loader = GravityLoader(logger)
    
    # Load all gravity files
    gravity_data = loader.load_gravity_directory(data_dir)
    
    # Process and save
    processed_dir = f"data/processed/gravity/{region}"
    loader.save_gravity_data(gravity_data, processed_dir, format="netcdf")
    
    # Create database
    return GravityDatabase(processed_dir, logger)
