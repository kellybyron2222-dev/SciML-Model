"""
LiDAR topographic data loader for Western Canada subsurface characterization.
Supports LiDAR point clouds and Digital Elevation Models (DEMs) from OpenTopography and provincial sources.
"""

import numpy as np
import pandas as pd
import xarray as xr
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import laspy
from datetime import datetime

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.coordinates import CoordinateTransformer, RegionalBounds
from utils.file_io import FileManager, DataLoader, DataSaver, CacheManager
from utils.logging import SciMLLogger


class LidarLoader:
    """Load and process LiDAR topographic data."""
    
    # Known LiDAR data sources for Western Canada
    LIDAR_SOURCES = {
        'opentopography': {
            'name': 'OpenTopography',
            'url': 'https://opentopography.org/',
            'api_endpoint': 'https://portal.opentopography.org/API',
            'description': 'Global LiDAR data portal'
        },
        'provincial_lidar': {
            'name': 'Provincial LiDAR Inventories',
            'description': 'Provincial LiDAR collections'
        }
    }
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize LiDAR loader.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("lidar_loader")
        self.file_manager = FileManager()
        self.cache_manager = CacheManager()
        self.coord_transformer = CoordinateTransformer()
    
    def load_las_file(self, file_path: str) -> laspy.LasData:
        """
        Load a LAS/LAZ point cloud file.
        
        Args:
            file_path: Path to LAS/LAZ file
            
        Returns:
            LasData object
        """
        try:
            las = laspy.read(file_path)
            self.logger.info(f"Loaded LAS file: {file_path}")
            self.logger.info(f"Points: {len(las.points)}, Header: {las.header.version}")
            return las
        except Exception as e:
            self.logger.error(f"Error loading LAS file {file_path}: {str(e)}")
            raise
    
    def extract_lidar_metadata(self, las: laspy.LasData) -> Dict:
        """
        Extract metadata from LAS file.
        
        Args:
            las: LasData object
            
        Returns:
            Dictionary of LiDAR metadata
        """
        metadata = {
            'num_points': len(las.points),
            'version': las.header.version,
            'point_format': las.header.point_format,
            'scale_x': las.header.scale[0],
            'scale_y': las.header.scale[1],
            'scale_z': las.header.scale[2],
            'offset_x': las.header.offset[0],
            'offset_y': las.header.offset[1],
            'offset_z': las.header.offset[2],
            'min_x': las.header.min[0],
            'min_y': las.header.min[1],
            'min_z': las.header.min[2],
            'max_x': las.header.max[0],
            'max_y': las.header.max[1],
            'max_z': las.header.max[2],
        }
        
        # Calculate bounds
        metadata['bounds'] = (
            metadata['min_x'], metadata['max_x'],
            metadata['min_y'], metadata['max_y']
        )
        
        # Calculate elevation range
        metadata['elevation_range'] = (metadata['min_z'], metadata['max_z'])
        
        return metadata
    
    def extract_lidar_points(self, las: laspy.LasData) -> pd.DataFrame:
        """
        Extract point data from LAS file as DataFrame.
        
        Args:
            las: LasData object
            
        Returns:
            DataFrame with point coordinates and attributes
        """
        # Extract basic coordinates
        points = pd.DataFrame({
            'x': las.x,
            'y': las.y,
            'z': las.z,
        })
        
        # Extract additional attributes if available
        if hasattr(las, 'intensity'):
            points['intensity'] = las.intensity
        
        if hasattr(las, 'return_number'):
            points['return_number'] = las.return_number
        
        if hasattr(las, 'number_of_returns'):
            points['number_of_returns'] = las.number_of_returns
        
        if hasattr(las, 'classification'):
            points['classification'] = las.classification
        
        if hasattr(las, 'scan_angle_rank'):
            points['scan_angle'] = las.scan_angle_rank
        
        self.logger.info(f"Extracted {len(points)} LiDAR points")
        return points
    
    def load_dem_geotiff(self, file_path: str) -> Tuple[np.ndarray, Dict]:
        """
        Load Digital Elevation Model from GeoTIFF file.
        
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
            self.logger.info(f"Loaded DEM GeoTIFF: {file_path}")
            self.logger.info(f"Data shape: {data.shape}, Elevation range: [{np.nanmin(data)}, {np.nanmax(data)}]")
            return data, metadata
        except Exception as e:
            self.logger.error(f"Error loading DEM GeoTIFF {file_path}: {str(e)}")
            raise
    
    def points_to_dem(self, points: pd.DataFrame,
                     resolution: float = 1.0,
                     method: str = 'mean') -> Tuple[np.ndarray, Dict]:
        """
        Convert LiDAR point cloud to Digital Elevation Model.
        
        Args:
            points: DataFrame with x, y, z coordinates
            resolution: Grid resolution in meters
            method: Aggregation method ('mean', 'max', 'min')
            
        Returns:
            Tuple of (DEM array, metadata dict)
        """
        from scipy.interpolate import griddata
        
        # Extract coordinates
        x = points['x'].values
        y = points['y'].values
        z = points['z'].values
        
        # Remove NaN values
        mask = ~np.isnan(z)
        x = x[mask]
        y = y[mask]
        z = z[mask]
        
        # Create grid
        x_min, x_max = x.min(), x.max()
        y_min, y_max = y.min(), y.max()
        
        x_coords = np.arange(x_min, x_max + resolution, resolution)
        y_coords = np.arange(y_min, y_max + resolution, resolution)
        xx, yy = np.meshgrid(x_coords, y_coords)
        
        # Interpolate to grid
        grid_points = np.column_stack([xx.ravel(), yy.ravel()])
        point_coords = np.column_stack([x, y])
        
        if method == 'mean':
            # Use griddata for interpolation
            grid_z = griddata(point_coords, z, grid_points, method='linear')
        elif method == 'max':
            # Use maximum elevation in each cell
            grid_z = np.zeros(len(grid_points))
            for i, (gx, gy) in enumerate(grid_points):
                # Find points in cell
                cell_mask = (np.abs(x - gx) < resolution/2) & (np.abs(y - gy) < resolution/2)
                if np.any(cell_mask):
                    grid_z[i] = z[cell_mask].max()
                else:
                    grid_z[i] = np.nan
        elif method == 'min':
            # Use minimum elevation in each cell
            grid_z = np.zeros(len(grid_points))
            for i, (gx, gy) in enumerate(grid_points):
                cell_mask = (np.abs(x - gx) < resolution/2) & (np.abs(y - gy) < resolution/2)
                if np.any(cell_mask):
                    grid_z[i] = z[cell_mask].min()
                else:
                    grid_z[i] = np.nan
        else:
            raise ValueError(f"Unknown method: {method}")
        
        # Reshape to grid
        dem = grid_z.reshape(xx.shape)
        
        # Create metadata
        metadata = {
            'resolution': resolution,
            'bounds': (x_min, y_min, x_max, y_max),
            'width': len(x_coords),
            'height': len(y_coords),
            'nodata': np.nan
        }
        
        self.logger.info(f"Created DEM from {len(points)} points: {dem.shape}")
        return dem, metadata
    
    def calculate_slope(self, dem: np.ndarray,
                      resolution: float = 1.0) -> np.ndarray:
        """
        Calculate slope from DEM.
        
        Args:
            dem: Digital Elevation Model array
            resolution: Grid resolution in meters
            
        Returns:
            Slope array in degrees
        """
        from scipy.ndimage import gradient
        
        # Calculate gradients
        dy, dx = gradient(dem, resolution)
        
        # Calculate slope in degrees
        slope = np.arctan(np.sqrt(dx**2 + dy**2)) * 180.0 / np.pi
        
        self.logger.info("Calculated slope from DEM")
        return slope
    
    def calculate_aspect(self, dem: np.ndarray,
                       resolution: float = 1.0) -> np.ndarray:
        """
        Calculate aspect from DEM.
        
        Args:
            dem: Digital Elevation Model array
            resolution: Grid resolution in meters
            
        Returns:
            Aspect array in degrees (0-360)
        """
        from scipy.ndimage import gradient
        
        # Calculate gradients
        dy, dx = gradient(dem, resolution)
        
        # Calculate aspect in degrees
        aspect = np.arctan2(dy, -dx) * 180.0 / np.pi
        aspect = (90.0 - aspect) % 360.0
        
        self.logger.info("Calculated aspect from DEM")
        return aspect
    
    def lidar_to_xarray(self, data: np.ndarray,
                       metadata: Dict,
                       data_type: str = 'elevation') -> xr.Dataset:
        """
        Convert LiDAR raster data to xarray Dataset.
        
        Args:
            data: 2D LiDAR data array
            metadata: Metadata dictionary
            data_type: Type of data ('elevation', 'slope', 'aspect')
            
        Returns:
            xarray Dataset
        """
        # Extract coordinates from bounds
        bounds = metadata.get('bounds', metadata.get('bounds', (0, 0, metadata['width'], metadata['height'])))
        x_min, y_min, x_max, y_max = bounds
        
        resolution = metadata.get('resolution', 1.0)
        
        # Create coordinate arrays
        if 'transform' in metadata:
            transform = metadata['transform']
            x_coords = np.arange(metadata['width']) * transform.a + transform.c
            y_coords = np.arange(metadata['height']) * transform.e + transform.f
        else:
            x_coords = np.arange(x_min, x_max + resolution, resolution)
            y_coords = np.arange(y_min, y_max + resolution, resolution)
        
        # Create dataset
        ds = xr.Dataset(
            {data_type: (['y', 'x'], data)},
            coords={
                'x': x_coords,
                'y': y_coords,
                'crs': metadata.get('crs', 'EPSG:4326')
            }
        )
        
        return ds
    
    def filter_by_region(self, data: np.ndarray,
                        metadata: Dict,
                        region: str = "alberta") -> Tuple[np.ndarray, Dict]:
        """
        Filter LiDAR data to regional bounds.
        
        Args:
            data: 2D LiDAR data array
            metadata: Metadata dictionary
            region: Region name
            
        Returns:
            Tuple of (filtered data, updated metadata)
        """
        bounds = RegionalBounds.get_bounds(region)
        lat_min, lat_max, lon_min, lon_max = bounds
        
        # Convert bounds to data coordinates
        if 'transform' in metadata:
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
        else:
            # For data without transform, use bounds directly
            x_min, y_min, x_max, y_max = metadata['bounds']
            resolution = metadata.get('resolution', 1.0)
            
            # Calculate indices
            col_start = int((lon_min - x_min) / resolution)
            col_end = int((lon_max - x_min) / resolution)
            row_start = int((y_max - y_min) / resolution)
            row_end = int((y_min - y_min) / resolution)
            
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
        
        self.logger.info(f"Filtered to {region}: {filtered_data.shape}")
        return filtered_data, updated_metadata
    
    def load_lidar_directory(self, directory: str,
                           pattern: str = "*.las",
                           recursive: bool = True) -> Dict[str, Dict]:
        """
        Load all LiDAR files from a directory.
        
        Args:
            directory: Directory path
            pattern: File pattern to match
            recursive: Search subdirectories
            
        Returns:
            Dictionary mapping file paths to LiDAR data
        """
        lidar_data = {}
        dir_path = Path(directory)
        
        if recursive:
            lidar_files = list(dir_path.rglob(pattern))
        else:
            lidar_files = list(dir_path.glob(pattern))
        
        self.logger.info(f"Found {len(lidar_files)} LiDAR files in {directory}")
        
        for lidar_file in lidar_files:
            try:
                if lidar_file.suffix in ['.las', '.laz']:
                    las = self.load_las_file(str(lidar_file))
                    metadata = self.extract_lidar_metadata(las)
                    points = self.extract_lidar_points(las)
                    
                    lidar_data[str(lidar_file)] = {
                        'metadata': metadata,
                        'data': points,
                        'las_object': las,
                        'format': 'las'
                    }
                elif lidar_file.suffix in ['.tif', '.tiff']:
                    data, metadata = self.load_dem_geotiff(str(lidar_file))
                    data_xr = self.lidar_to_xarray(data, metadata)
                    
                    lidar_data[str(lidar_file)] = {
                        'metadata': metadata,
                        'data': data,
                        'data_xarray': data_xr,
                        'format': 'geotiff'
                    }
                
            except Exception as e:
                self.logger.error(f"Error processing {lidar_file}: {str(e)}")
                continue
        
        self.logger.info(f"Successfully loaded {len(lidar_data)} LiDAR files")
        return lidar_data
    
    def save_lidar_data(self, lidar_data: Dict[str, Dict],
                       output_dir: str,
                       format: str = "netcdf") -> None:
        """
        Save LiDAR data to disk.
        
        Args:
            lidar_data: Dictionary of LiDAR data
            output_dir: Output directory
            format: Output format (netcdf, geotiff, parquet)
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for file_path, lidar in lidar_data.items():
            original_name = Path(file_path).stem
            output_file = output_path / f"{original_name}"
            
            if format == "netcdf":
                if lidar['format'] == 'geotiff':
                    output_file = output_file.with_suffix('.nc')
                    DataSaver.save_netcdf(lidar['data_xarray'], str(output_file))
                else:
                    # Convert LAS points to DEM and save as NetCDF
                    dem, dem_metadata = self.points_to_dem(lidar['data'])
                    dem_xr = self.lidar_to_xarray(dem, dem_metadata)
                    output_file = output_file.with_suffix('_dem.nc')
                    DataSaver.save_netcdf(dem_xr, str(output_file))
                    
            elif format == "geotiff":
                if lidar['format'] == 'geotiff':
                    output_file = output_file.with_suffix('.tif')
                    DataSaver.save_geotiff(
                        lidar['data'],
                        lidar['metadata']['transform'],
                        str(lidar['metadata']['crs']),
                        str(output_file)
                    )
                else:
                    # Convert LAS points to DEM and save as GeoTIFF
                    dem, dem_metadata = self.points_to_dem(lidar['data'])
                    
                    # Create transform
                    bounds = dem_metadata['bounds']
                    resolution = dem_metadata['resolution']
                    transform = rasterio.Affine.translation(bounds[0], bounds[1])
                    transform = transform * rasterio.Affine.scale(resolution, resolution)
                    
                    output_file = output_file.with_suffix('_dem.tif')
                    DataSaver.save_geotiff(dem, transform, 'EPSG:4326', str(output_file))
                    
            elif format == "parquet":
                if lidar['format'] == 'las':
                    output_file = output_file.with_suffix('.parquet')
                    DataSaver.save_parquet(lidar['data'], str(output_file))
                else:
                    self.logger.warning(f"Cannot convert GeoTIFF to parquet directly: {file_path}")
        
        self.logger.info(f"Saved {len(lidar_data)} LiDAR files to {output_dir}")


class LidarDatabase:
    """Database interface for LiDAR data."""
    
    def __init__(self, data_dir: str = "data/processed/lidar",
                 logger: Optional[SciMLLogger] = None):
        """
        Initialize LiDAR database.
        
        Args:
            data_dir: Directory containing processed LiDAR data
            logger: Logger instance
        """
        self.data_dir = Path(data_dir)
        self.logger = logger or SciMLLogger("lidar_database")
        self.file_manager = FileManager()
        self.lidar_index = {}
        self._build_index()
    
    def _build_index(self) -> None:
        """Build index of available LiDAR datasets."""
        if not self.data_dir.exists():
            self.logger.warning(f"Data directory does not exist: {self.data_dir}")
            return
        
        for lidar_file in self.data_dir.glob("*.nc"):
            dataset_name = lidar_file.stem
            self.lidar_index[dataset_name] = {
                'file_path': str(lidar_file),
                'file_size': lidar_file.stat().st_size,
                'modified_time': datetime.fromtimestamp(lidar_file.stat().st_mtime),
                'format': 'netcdf'
            }
        
        for lidar_file in self.data_dir.glob("*.tif"):
            dataset_name = lidar_file.stem
            if dataset_name not in self.lidar_index:
                self.lidar_index[dataset_name] = {
                    'file_path': str(lidar_file),
                    'file_size': lidar_file.stat().st_size,
                    'modified_time': datetime.fromtimestamp(lidar_file.stat().st_mtime),
                    'format': 'geotiff'
                }
        
        self.logger.info(f"Built index with {len(self.lidar_index)} LiDAR datasets")
    
    def get_dataset_list(self) -> List[str]:
        """
        Get list of available LiDAR datasets.
        
        Returns:
            List of dataset names
        """
        return list(self.lidar_index.keys())
    
    def load_dataset(self, dataset_name: str) -> xr.Dataset:
        """
        Load LiDAR dataset by name.
        
        Args:
            dataset_name: Name of LiDAR dataset
            
        Returns:
            xarray Dataset with LiDAR data
        """
        if dataset_name not in self.lidar_index:
            raise ValueError(f"LiDAR dataset not found: {dataset_name}")
        
        dataset_info = self.lidar_index[dataset_name]
        file_path = dataset_info['file_path']
        
        if dataset_info['format'] == 'netcdf':
            return DataLoader.load_netcdf(file_path)
        elif dataset_info['format'] == 'geotiff':
            data, metadata = DataLoader.load_geotiff(file_path)
            loader = LidarLoader(self.logger)
            return loader.lidar_to_xarray(data, metadata)
        else:
            raise ValueError(f"Unsupported format: {dataset_info['format']}")
    
    def get_statistics(self) -> Dict:
        """
        Get database statistics.
        
        Returns:
            Dictionary of statistics
        """
        return {
            'total_datasets': len(self.lidar_index),
            'total_size_mb': sum(d['file_size'] for d in self.lidar_index.values()) / (1024**2),
            'dataset_names': list(self.lidar_index.keys())
        }


def load_lidar_data(data_dir: str,
                   region: str = "alberta",
                   logger: Optional[SciMLLogger] = None) -> LidarDatabase:
    """
    Convenience function to load LiDAR data.
    
    Args:
        data_dir: Directory containing LiDAR files
        region: Region to filter by
        logger: Logger instance
        
    Returns:
        LidarDatabase instance
    """
    loader = LidarLoader(logger)
    
    # Load all LiDAR files
    lidar_data = loader.load_lidar_directory(data_dir)
    
    # Process and save
    processed_dir = f"data/processed/lidar/{region}"
    loader.save_lidar_data(lidar_data, processed_dir, format="netcdf")
    
    # Create database
    return LidarDatabase(processed_dir, logger)
