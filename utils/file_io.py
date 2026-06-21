"""
File I/O utilities for handling various geospatial and subsurface data formats.
Supports LAS files, SEGY, GeoTIFF, Shapefiles, and other common formats.
"""

import os
import pickle
import json
import yaml
from pathlib import Path
from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
import rasterio
from rasterio.transform import Affine


class FileManager:
    """Manages file paths and directory operations."""
    
    def __init__(self, base_dir: str = "."):
        """
        Initialize file manager.
        
        Args:
            base_dir: Base directory for file operations
        """
        self.base_dir = Path(base_dir)
        self.ensure_directory(self.base_dir)
    
    def ensure_directory(self, path: Union[str, Path]) -> Path:
        """
        Ensure directory exists, create if it doesn't.
        
        Args:
            path: Directory path
            
        Returns:
            Path object
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        return path
    
    def get_path(self, relative_path: str) -> Path:
        """
        Get absolute path from relative path.
        
        Args:
            relative_path: Relative path from base directory
            
        Returns:
            Absolute Path object
        """
        return (self.base_dir / relative_path).resolve()
    
    def list_files(self, directory: str, pattern: str = "*") -> List[Path]:
        """
        List files in directory matching pattern.
        
        Args:
            directory: Directory path
            pattern: File pattern (e.g., "*.las")
            
        Returns:
            List of Path objects
        """
        dir_path = self.get_path(directory)
        return list(dir_path.glob(pattern))
    
    def file_exists(self, file_path: str) -> bool:
        """
        Check if file exists.
        
        Args:
            file_path: File path
            
        Returns:
            True if file exists
        """
        return self.get_path(file_path).exists()
    
    def get_file_size(self, file_path: str) -> int:
        """
        Get file size in bytes.
        
        Args:
            file_path: File path
            
        Returns:
            File size in bytes
        """
        return self.get_path(file_path).stat().st_size


class DataLoader:
    """Load various data formats common in subsurface characterization."""
    
    @staticmethod
    def load_csv(file_path: str, **kwargs) -> pd.DataFrame:
        """
        Load CSV file.
        
        Args:
            file_path: Path to CSV file
            **kwargs: Additional arguments for pd.read_csv
            
        Returns:
            DataFrame
        """
        return pd.read_csv(file_path, **kwargs)
    
    @staticmethod
    def load_parquet(file_path: str, **kwargs) -> pd.DataFrame:
        """
        Load Parquet file.
        
        Args:
            file_path: Path to Parquet file
            **kwargs: Additional arguments for pd.read_parquet
            
        Returns:
            DataFrame
        """
        return pd.read_parquet(file_path, **kwargs)
    
    @staticmethod
    def load_json(file_path: str) -> Dict:
        """
        Load JSON file.
        
        Args:
            file_path: Path to JSON file
            
        Returns:
            Dictionary
        """
        with open(file_path, 'r') as f:
            return json.load(f)
    
    @staticmethod
    def load_yaml(file_path: str) -> Dict:
        """
        Load YAML file.
        
        Args:
            file_path: Path to YAML file
            
        Returns:
            Dictionary
        """
        with open(file_path, 'r') as f:
            return yaml.safe_load(f)
    
    @staticmethod
    def load_npy(file_path: str) -> np.ndarray:
        """
        Load NumPy array file.
        
        Args:
            file_path: Path to .npy file
            
        Returns:
            NumPy array
        """
        return np.load(file_path)
    
    @staticmethod
    def load_netcdf(file_path: str, **kwargs) -> xr.Dataset:
        """
        Load NetCDF file.
        
        Args:
            file_path: Path to NetCDF file
            **kwargs: Additional arguments for xr.open_dataset
            
        Returns:
            xarray Dataset
        """
        return xr.open_dataset(file_path, **kwargs)
    
    @staticmethod
    def load_geotiff(file_path: str) -> tuple:
        """
        Load GeoTIFF file.
        
        Args:
            file_path: Path to GeoTIFF file
            
        Returns:
            Tuple of (data, transform, crs)
        """
        with rasterio.open(file_path) as src:
            data = src.read(1)
            transform = src.transform
            crs = src.crs
        return data, transform, crs
    
    @staticmethod
    def load_shapefile(file_path: str) -> gpd.GeoDataFrame:
        """
        Load shapefile.
        
        Args:
            file_path: Path to shapefile
            
        Returns:
            GeoDataFrame
        """
        return gpd.read_file(file_path)
    
    @staticmethod
    def load_pickle(file_path: str) -> Any:
        """
        Load pickle file.
        
        Args:
            file_path: Path to pickle file
            
        Returns:
            Unpickled object
        """
        with open(file_path, 'rb') as f:
            return pickle.load(f)


class DataSaver:
    """Save data in various formats."""
    
    @staticmethod
    def save_csv(data: pd.DataFrame, file_path: str, **kwargs) -> None:
        """
        Save DataFrame to CSV.
        
        Args:
            data: DataFrame to save
            file_path: Output file path
            **kwargs: Additional arguments for df.to_csv
        """
        data.to_csv(file_path, **kwargs)
    
    @staticmethod
    def save_parquet(data: pd.DataFrame, file_path: str, **kwargs) -> None:
        """
        Save DataFrame to Parquet.
        
        Args:
            data: DataFrame to save
            file_path: Output file path
            **kwargs: Additional arguments for df.to_parquet
        """
        data.to_parquet(file_path, **kwargs)
    
    @staticmethod
    def save_json(data: Dict, file_path: str, indent: int = 2) -> None:
        """
        Save dictionary to JSON.
        
        Args:
            data: Dictionary to save
            file_path: Output file path
            indent: JSON indentation
        """
        with open(file_path, 'w') as f:
            json.dump(data, f, indent=indent)
    
    @staticmethod
    def save_yaml(data: Dict, file_path: str) -> None:
        """
        Save dictionary to YAML.
        
        Args:
            data: Dictionary to save
            file_path: Output file path
        """
        with open(file_path, 'w') as f:
            yaml.dump(data, f, default_flow_style=False)
    
    @staticmethod
    def save_npy(data: np.ndarray, file_path: str) -> None:
        """
        Save NumPy array to .npy file.
        
        Args:
            data: NumPy array to save
            file_path: Output file path
        """
        np.save(file_path, data)
    
    @staticmethod
    def save_netcdf(data: xr.Dataset, file_path: str, **kwargs) -> None:
        """
        Save xarray Dataset to NetCDF.
        
        Args:
            data: Dataset to save
            file_path: Output file path
            **kwargs: Additional arguments for dataset.to_netcdf
        """
        data.to_netcdf(file_path, **kwargs)
    
    @staticmethod
    def save_geotiff(data: np.ndarray, transform: Affine, crs: str, 
                    file_path: str) -> None:
        """
        Save array to GeoTIFF.
        
        Args:
            data: 2D array to save
            transform: Affine transformation
            crs: Coordinate reference system
            file_path: Output file path
        """
        height, width = data.shape
        with rasterio.open(
            file_path,
            'w',
            driver='GTiff',
            height=height,
            width=width,
            count=1,
            dtype=data.dtype,
            crs=crs,
            transform=transform,
        ) as dst:
            dst.write(data, 1)
    
    @staticmethod
    def save_shapefile(data: gpd.GeoDataFrame, file_path: str) -> None:
        """
        Save GeoDataFrame to shapefile.
        
        Args:
            data: GeoDataFrame to save
            file_path: Output file path
        """
        data.to_file(file_path)
    
    @staticmethod
    def save_pickle(data: Any, file_path: str) -> None:
        """
        Save object to pickle file.
        
        Args:
            data: Object to pickle
            file_path: Output file path
        """
        with open(file_path, 'wb') as f:
            pickle.dump(data, f)


class ConfigManager:
    """Manage configuration files."""
    
    def __init__(self, config_dir: str = "config"):
        """
        Initialize configuration manager.
        
        Args:
            config_dir: Directory containing configuration files
        """
        self.config_dir = Path(config_dir)
        self.file_manager = FileManager()
    
    def load_config(self, config_name: str) -> Dict:
        """
        Load configuration file.
        
        Args:
            config_name: Name of configuration file (with or without extension)
            
        Returns:
            Configuration dictionary
        """
        config_path = self.config_dir / f"{config_name}.yaml"
        if not config_path.exists():
            config_path = self.config_dir / f"{config_name}.yml"
        if not config_path.exists():
            config_path = self.config_dir / config_name
        
        if config_path.suffix in ['.yaml', '.yml']:
            return DataLoader.load_yaml(str(config_path))
        elif config_path.suffix == '.json':
            return DataLoader.load_json(str(config_path))
        else:
            raise ValueError(f"Unsupported config format: {config_path.suffix}")
    
    def save_config(self, config: Dict, config_name: str) -> None:
        """
        Save configuration file.
        
        Args:
            config: Configuration dictionary
            config_name: Name of configuration file
        """
        config_path = self.config_dir / f"{config_name}.yaml"
        DataSaver.save_yaml(config, str(config_path))


class CacheManager:
    """Manage cached data to avoid redundant processing."""
    
    def __init__(self, cache_dir: str = "data/cache", max_size_gb: float = 50):
        """
        Initialize cache manager.
        
        Args:
            cache_dir: Cache directory
            max_size_gb: Maximum cache size in GB
        """
        self.cache_dir = Path(cache_dir)
        self.max_size_bytes = max_size_gb * 1024**3
        self.file_manager = FileManager()
        self.file_manager.ensure_directory(self.cache_dir)
    
    def get_cache_key(self, data_source: str, params: Dict) -> str:
        """
        Generate cache key from data source and parameters.
        
        Args:
            data_source: Data source identifier
            params: Dictionary of parameters
            
        Returns:
            Cache key string
        """
        import hashlib
        param_str = json.dumps(params, sort_keys=True)
        key_string = f"{data_source}_{param_str}"
        return hashlib.md5(key_string.encode()).hexdigest()
    
    def is_cached(self, cache_key: str) -> bool:
        """
        Check if data is cached.
        
        Args:
            cache_key: Cache key
            
        Returns:
            True if cached
        """
        cache_file = self.cache_dir / f"{cache_key}.pkl"
        return cache_file.exists()
    
    def load_from_cache(self, cache_key: str) -> Any:
        """
        Load data from cache.
        
        Args:
            cache_key: Cache key
            
        Returns:
            Cached data
        """
        cache_file = self.cache_dir / f"{cache_key}.pkl"
        return DataLoader.load_pickle(str(cache_file))
    
    def save_to_cache(self, data: Any, cache_key: str) -> None:
        """
        Save data to cache.
        
        Args:
            data: Data to cache
            cache_key: Cache key
        """
        # Check cache size and clean if necessary
        self._clean_cache_if_needed()
        
        cache_file = self.cache_dir / f"{cache_key}.pkl"
        DataSaver.save_pickle(data, str(cache_file))
    
    def _clean_cache_if_needed(self) -> None:
        """Clean cache if size exceeds maximum."""
        total_size = sum(f.stat().st_size for f in self.cache_dir.glob('*'))
        
        if total_size > self.max_size_bytes:
            # Delete oldest files until under limit
            files = sorted(self.cache_dir.glob('*'), key=lambda x: x.stat().st_mtime)
            
            while total_size > self.max_size_bytes * 0.9 and files:
                oldest_file = files.pop(0)
                file_size = oldest_file.stat().st_size
                oldest_file.unlink()
                total_size -= file_size
    
    def clear_cache(self) -> None:
        """Clear all cached data."""
        for cache_file in self.cache_dir.glob('*'):
            cache_file.unlink()
