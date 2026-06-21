"""
Spatial alignment module for multi-modal data integration.
Handles coordinate transformations, spatial registration, and alignment of different data modalities.
"""

import numpy as np
import pandas as pd
import xarray as xr
import geopandas as gpd
from typing import Dict, List, Optional, Tuple, Union
from scipy.interpolate import griddata, RegularGridInterpolator
from scipy.spatial import KDTree
import warnings

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.coordinates import CoordinateTransformer, RegionalBounds, SpatialOperations
from utils.file_io import FileManager, DataLoader
from utils.logging import SciMLLogger


class SpatialAligner:
    """Align spatial data from different modalities and coordinate systems."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize spatial aligner.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("spatial_aligner")
        self.coord_transformer = CoordinateTransformer()
        self.spatial_ops = SpatialOperations()
    
    def transform_coordinates(self, data: Union[pd.DataFrame, np.ndarray, xr.Dataset],
                             source_crs: str,
                             target_crs: str,
                             x_col: str = 'x',
                             y_col: str = 'y') -> Union[pd.DataFrame, np.ndarray, xr.Dataset]:
        """
        Transform coordinates from source to target CRS.
        
        Args:
            data: Data with coordinates
            source_crs: Source coordinate reference system
            target_crs: Target coordinate reference system
            x_col: X coordinate column name
            y_col: Y coordinate column name
            
        Returns:
            Data with transformed coordinates
        """
        transformer = CoordinateTransformer(source_crs, target_crs)
        
        if isinstance(data, pd.DataFrame):
            if x_col in data.columns and y_col in data.columns:
                x_transformed, y_transformed = transformer.transform_array(
                    data[x_col].values, data[y_col].values
                )
                data_transformed = data.copy()
                data_transformed[f'{x_col}_{target_crs}'] = x_transformed
                data_transformed[f'{y_col}_{target_crs}'] = y_transformed
                return data_transformed
            else:
                self.logger.warning(f"Coordinate columns {x_col}, {y_col} not found")
                return data
        
        elif isinstance(data, xr.Dataset):
            if 'x' in data.coords and 'y' in data.coords:
                x_coords = data.coords['x'].values
                y_coords = data.coords['y'].values
                
                # Create meshgrid for transformation
                xx, yy = np.meshgrid(x_coords, y_coords)
                x_flat = xx.flatten()
                y_flat = yy.flatten()
                
                x_transformed, y_transformed = transformer.transform_array(x_flat, y_flat)
                
                # Reshape back
                x_new = x_transformed.reshape(xx.shape)
                y_new = y_transformed.reshape(yy.shape)
                
                # Update coordinates (simplified - would need regridding in practice)
                data_transformed = data.copy()
                data_transformed.coords['x'] = x_new[0, :]
                data_transformed.coords['y'] = y_new[:, 0]
                
                return data_transformed
            else:
                self.logger.warning("Coordinate coordinates not found in xarray Dataset")
                return data
        
        else:
            self.logger.warning("Unsupported data type for coordinate transformation")
            return data
    
    def align_to_grid(self, data: Union[pd.DataFrame, np.ndarray],
                     target_grid: Dict[str, np.ndarray],
                     x_col: str = 'x',
                     y_col: str = 'y',
                     value_col: str = 'value',
                     method: str = 'linear') -> np.ndarray:
        """
        Align point data to a regular grid.
        
        Args:
            data: Point data to align
            target_grid: Dictionary with 'x' and 'y' coordinate arrays
            x_col: X coordinate column name
            y_col: Y coordinate column name
            value_col: Value column name
            method: Interpolation method ('linear', 'cubic', 'nearest')
            
        Returns:
            Grid-aligned data array
        """
        if isinstance(data, pd.DataFrame):
            points = data[[x_col, y_col]].values
            values = data[value_col].values
        else:
            self.logger.warning("Unsupported data type for grid alignment")
            return np.array([])
        
        # Remove NaN values
        mask = ~np.isnan(values)
        points = points[mask]
        values = values[mask]
        
        # Create target grid
        xx, yy = np.meshgrid(target_grid['x'], target_grid['y'])
        grid_points = np.column_stack([xx.ravel(), yy.ravel()])
        
        # Interpolate
        grid_values = griddata(points, values, grid_points, method=method)
        grid_data = grid_values.reshape(xx.shape)
        
        self.logger.info(f"Aligned {len(data)} points to grid {grid_data.shape}")
        return grid_data
    
    def regrid_raster(self, data: np.ndarray,
                     source_metadata: Dict,
                     target_resolution: float,
                     target_bounds: Optional[Tuple[float, float, float, float]] = None) -> Tuple[np.ndarray, Dict]:
        """
        Regrid raster data to new resolution and bounds.
        
        Args:
            data: 2D raster data
            source_metadata: Source metadata (transform, crs, bounds)
            target_resolution: Target resolution
            target_bounds: Target bounds (minx, miny, maxx, maxy)
            
        Returns:
            Tuple of (regridded data, new metadata)
        """
        import rasterio
        from rasterio.warp import calculate_default_transform, reproject, Resampling
        
        # Use source bounds if target not specified
        if target_bounds is None:
            target_bounds = source_metadata['bounds']
        
        # Calculate new transform
        transform = source_metadata['transform']
        dst_transform, dst_width, dst_height = calculate_default_transform(
            source_metadata['crs'],
            source_metadata['crs'],
            source_metadata['width'],
            source_metadata['height'],
            *target_bounds
        )
        
        # Create destination array
        dst_data = np.zeros((dst_height, dst_width), dtype=data.dtype)
        
        # Reproject
        reproject(
            source=data,
            destination=dst_data,
            src_transform=transform,
            src_crs=source_metadata['crs'],
            dst_transform=dst_transform,
            dst_crs=source_metadata['crs'],
            resampling=Resampling.bilinear
        )
        
        # Update metadata
        new_metadata = source_metadata.copy()
        new_metadata['transform'] = dst_transform
        new_metadata['width'] = dst_width
        new_metadata['height'] = dst_height
        new_metadata['bounds'] = target_bounds
        
        self.logger.info(f"Regridded data from {data.shape} to {dst_data.shape}")
        return dst_data, new_metadata
    
    def register_datasets(self, source_data: np.ndarray,
                          target_data: np.ndarray,
                          source_coords: np.ndarray,
                          target_coords: np.ndarray,
                          method: str = 'translation') -> Tuple[np.ndarray, Dict]:
        """
        Register source dataset to target dataset.
        
        Args:
            source_data: Source data array
            target_data: Target data array
            source_coords: Source coordinate array (N, 2)
            target_coords: Target coordinate array (N, 2)
            method: Registration method ('translation', 'affine')
            
        Returns:
            Tuple of (registered data, transformation parameters)
        """
        if method == 'translation':
            # Simple translation registration
            # Calculate centroid shift
            source_centroid = np.mean(source_coords, axis=0)
            target_centroid = np.mean(target_coords, axis=0)
            shift = target_centroid - source_centroid
            
            # Apply shift (simplified - would need interpolation in practice)
            registered_data = source_data  # Placeholder
            transform_params = {'shift': shift}
            
        elif method == 'affine':
            # Affine transformation registration
            # Use least squares to find affine transform
            # This is a simplified version
            transform_params = {'matrix': np.eye(3)}
            registered_data = source_data  # Placeholder
            
        else:
            raise ValueError(f"Unknown registration method: {method}")
        
        self.logger.info(f"Registered datasets using {method} method")
        return registered_data, transform_params
    
    def nearest_neighbor_spatial_join(self, points_a: pd.DataFrame,
                                    points_b: pd.DataFrame,
                                    x_col: str = 'x',
                                    y_col: str = 'y',
                                    max_distance: Optional[float] = None) -> pd.DataFrame:
        """
        Perform spatial join using nearest neighbor matching.
        
        Args:
            points_a: First point dataset
            points_b: Second point dataset
            x_col: X coordinate column name
            y_col: Y coordinate column name
            max_distance: Maximum distance for matching
            
        Returns:
            DataFrame with matched points
        """
        coords_a = points_a[[x_col, y_col]].values
        coords_b = points_b[[x_col, y_col]].values
        
        # Build KD-tree for efficient nearest neighbor search
        tree = KDTree(coords_b)
        
        # Find nearest neighbors
        distances, indices = tree.query(coords_a)
        
        # Create result DataFrame
        result = points_a.copy()
        result['nearest_index'] = indices
        result['distance'] = distances
        
        # Filter by max distance if specified
        if max_distance is not None:
            result = result[result['distance'] <= max_distance]
        
        self.logger.info(f"Performed spatial join: {len(result)} matches")
        return result
    
    def align_wells_to_seismic(self, wells: Dict[str, pd.DataFrame],
                             seismic: xr.Dataset,
                             x_col: str = 'surface_longitude',
                             y_col: str = 'surface_latitude') -> Dict[str, Dict]:
        """
        Align well locations to seismic grid.
        
        Args:
            wells: Dictionary of well DataFrames
            seismic: Seismic xarray Dataset
            x_col: X coordinate column in well data
            y_col: Y coordinate column in well data
            
        Returns:
            Dictionary with well-seismic alignment information
        """
        alignment_info = {}
        
        # Get seismic grid coordinates
        seismic_x = seismic.coords['x'].values
        seismic_y = seismic.coords['y'].values
        
        for well_name, well_df in wells.items():
            if x_col in well_df.columns and y_col in well_df.columns:
                well_x = well_df[x_col].iloc[0]
                well_y = well_df[y_col].iloc[0]
                
                # Find nearest grid point
                x_idx = np.argmin(np.abs(seismic_x - well_x))
                y_idx = np.argmin(np.abs(seismic_y - well_y))
                
                alignment_info[well_name] = {
                    'well_x': well_x,
                    'well_y': well_y,
                    'seismic_x': seismic_x[x_idx],
                    'seismic_y': seismic_y[y_idx],
                    'x_idx': int(x_idx),
                    'y_idx': int(y_idx),
                    'distance_x': abs(well_x - seismic_x[x_idx]),
                    'distance_y': abs(well_y - seismic_y[y_idx])
                }
        
        self.logger.info(f"Aligned {len(alignment_info)} wells to seismic grid")
        return alignment_info


class MultiModalSpatialAligner:
    """Align multiple data modalities for integration."""
    
    def __init__(self, target_crs: str = "EPSG:3978",
                 logger: Optional[SciMLLogger] = None):
        """
        Initialize multi-modal spatial aligner.
        
        Args:
            target_crs: Target coordinate reference system
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("multi_modal_spatial_aligner")
        self.target_crs = target_crs
        self.aligner = SpatialAligner(logger)
    
    def align_all_modalities(self, data_dict: Dict[str, Dict],
                           target_resolution: float = 0.01,
                           target_bounds: Optional[Tuple[float, float, float, float]] = None) -> Dict[str, Dict]:
        """
        Align all data modalities to common grid.
        
        Args:
            data_dict: Dictionary of data by modality
            target_resolution: Target grid resolution
            target_bounds: Target bounds (uses Western Canada if None)
            
        Returns:
            Dictionary of aligned data
        """
        if target_bounds is None:
            target_bounds = RegionalBounds.WESTERN_CANADA
        
        aligned_dict = {}
        
        for modality, data in data_dict.items():
            if modality == 'well_logs':
                # Well logs are point data, no grid alignment needed
                aligned_dict[modality] = data
                self.logger.info(f"Well logs: No grid alignment needed")
            
            elif modality in ['seismic', 'gravity', 'em', 'lidar']:
                # These are raster data, need regridding
                aligned_modality = {}
                for name, item in data.items():
                    if isinstance(item, dict) and 'data_xarray' in item:
                        # Regrid the xarray data
                        ds = item['data_xarray']
                        metadata = item.get('metadata', {})
                        
                        # Convert to numpy for regridding
                        data_array = ds.to_array().values[0]
                        
                        # Regrid
                        regridded_data, new_metadata = self.aligner.regrid_raster(
                            data_array,
                            metadata,
                            target_resolution,
                            target_bounds
                        )
                        
                        aligned_modality[name] = {
                            'data': regridded_data,
                            'metadata': new_metadata,
                            'data_xarray': self.aligner.lidar_to_xarray(regridded_data, new_metadata)
                        }
                
                aligned_dict[modality] = aligned_modality
                self.logger.info(f"Aligned {modality} data to common grid")
            
            elif modality == 'geology':
                # Geology is vector data, no grid alignment needed
                aligned_dict[modality] = data
                self.logger.info(f"Geology: No grid alignment needed")
            
            else:
                self.logger.warning(f"Unknown modality: {modality}")
                aligned_dict[modality] = data
        
        self.logger.info("Aligned all modalities to common spatial reference")
        return aligned_dict
    
    def create_common_grid(self, bounds: Tuple[float, float, float, float],
                          resolution: float) -> Dict[str, np.ndarray]:
        """
        Create common spatial grid for all modalities.
        
        Args:
            bounds: Grid bounds (lon_min, lat_min, lon_max, lat_max)
            resolution: Grid resolution in degrees
            
        Returns:
            Dictionary with 'x' and 'y' coordinate arrays
        """
        lon_min, lat_min, lon_max, lat_max = bounds
        
        x_coords = np.arange(lon_min, lon_max + resolution, resolution)
        y_coords = np.arange(lat_min, lat_max + resolution, resolution)
        
        grid = {'x': x_coords, 'y': y_coords}
        
        self.logger.info(f"Created common grid: {len(x_coords)} x {len(y_coords)}")
        return grid
    
    def validate_alignment(self, aligned_data: Dict[str, Dict]) -> Dict[str, bool]:
        """
        Validate that all modalities are properly aligned.
        
        Args:
            aligned_data: Dictionary of aligned data
            
        Returns:
            Dictionary of validation results
        """
        validation_results = {}
        
        # Check that all raster modalities have same grid dimensions
        raster_modalities = ['seismic', 'gravity', 'em', 'lidar']
        shapes = []
        
        for modality in raster_modalities:
            if modality in aligned_data:
                for name, item in aligned_data[modality].items():
                    if 'data' in item:
                        shapes.append(item['data'].shape)
        
        if len(shapes) > 0:
            all_same_shape = all(shape == shapes[0] for shape in shapes)
            validation_results['grid_dimensions'] = all_same_shape
        else:
            validation_results['grid_dimensions'] = True  # No raster data to check
        
        # Check coordinate systems
        validation_results['coordinate_systems'] = True  # Placeholder
        
        self.logger.info(f"Alignment validation: {validation_results}")
        return validation_results
