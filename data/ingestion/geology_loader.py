"""
Geological map loader for Western Canada subsurface characterization.
Supports WMS/WFS services, shapefiles, and GeoTIFF for geological map overlays.
"""

import geopandas as gpd
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
import numpy as np
import requests
from owslib.wms import WebMapService
from owslib.wfs import WebFeatureService
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import json
from datetime import datetime

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.coordinates import CoordinateTransformer, RegionalBounds
from utils.file_io import FileManager, DataLoader, DataSaver, CacheManager
from utils.logging import SciMLLogger


class GeologyMapLoader:
    """Load and process geological maps for regional overlays."""
    
    # Known geological map services for Western Canada
    GEOLOGY_SERVICES = {
        'gsc_wms': {
            'name': 'Geological Survey of Canada WMS',
            'url': 'https://maps.canada.ca/geoserver/wms',
            'layers': [
                'GSC:GSC geological map of Canada',
                'GSC:Bedrock Geology',
            ]
        },
        'ags_wms': {
            'name': 'Alberta Geological Survey WMS',
            'url': 'https://ags.aer.ca/arcgis/rest/services',
            'layers': [
                'Geology/Bedrock_Geology',
                'Geology/Surficial_Geology',
            ]
        },
        'bcgs_wms': {
            'name': 'BC Geological Survey WMS',
            'url': 'https://www2.gov.bc.ca/geoserver/wms',
            'layers': [
                'pub:BCGS_GEOLOGY',
                'pub:BCGS_MINERAL_DEPOSITS',
            ]
        }
    }
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize geology map loader.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("geology_loader")
        self.file_manager = FileManager()
        self.cache_manager = CacheManager()
        self.coord_transformer = CoordinateTransformer()
    
    def load_shapefile(self, file_path: str) -> gpd.GeoDataFrame:
        """
        Load geological map from shapefile.
        
        Args:
            file_path: Path to shapefile
            
        Returns:
            GeoDataFrame with geological data
        """
        try:
            gdf = gpd.read_file(file_path)
            self.logger.info(f"Loaded shapefile: {file_path}")
            self.logger.info(f"Features: {len(gdf)}, Columns: {list(gdf.columns)}")
            return gdf
        except Exception as e:
            self.logger.error(f"Error loading shapefile {file_path}: {str(e)}")
            raise
    
    def load_geotiff(self, file_path: str) -> Tuple[np.ndarray, dict]:
        """
        Load geological map from GeoTIFF.
        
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
                    'nodata': src.nodata
                }
            self.logger.info(f"Loaded GeoTIFF: {file_path}")
            return data, metadata
        except Exception as e:
            self.logger.error(f"Error loading GeoTIFF {file_path}: {str(e)}")
            raise
    
    def connect_wms(self, service_name: str = 'gsc_wms') -> WebMapService:
        """
        Connect to WMS service.
        
        Args:
            service_name: Name of WMS service
            
        Returns:
            WebMapService object
        """
        if service_name not in self.GEOLOGY_SERVICES:
            raise ValueError(f"Unknown WMS service: {service_name}")
        
        service_info = self.GEOLOGY_SERVICES[service_name]
        try:
            wms = WebMapService(service_info['url'])
            self.logger.info(f"Connected to WMS: {service_info['name']}")
            return wms
        except Exception as e:
            self.logger.error(f"Error connecting to WMS {service_name}: {str(e)}")
            raise
    
    def get_wms_layer(self, wms: WebMapService, 
                     layer_name: str,
                     bounds: Tuple[float, float, float, float],
                     size: Tuple[int, int] = (1024, 1024),
                     format: str = 'image/png') -> bytes:
        """
        Get map image from WMS layer.
        
        Args:
            wms: WebMapService object
            layer_name: Name of layer to request
            bounds: Bounding box (minx, miny, maxx, maxy)
            size: Image size (width, height)
            format: Image format
            
        Returns:
            Image data as bytes
        """
        try:
            img = wms.getmap(
                layers=[layer_name],
                styles=[],
                srs='EPSG:4326',
                bbox=bounds,
                size=size,
                format=format,
                transparent=True
            )
            self.logger.info(f"Retrieved WMS layer: {layer_name}")
            return img.read()
        except Exception as e:
            self.logger.error(f"Error getting WMS layer {layer_name}: {str(e)}")
            raise
    
    def connect_wfs(self, service_name: str = 'gsc_wfs') -> WebFeatureService:
        """
        Connect to WFS service.
        
        Args:
            service_name: Name of WFS service
            
        Returns:
            WebFeatureService object
        """
        # Convert WMS URL to WFS URL
        if service_name == 'gsc_wms':
            wfs_url = 'https://maps.canada.ca/geoserver/wfs'
        else:
            raise ValueError(f"WFS not configured for: {service_name}")
        
        try:
            wfs = WebFeatureService(wfs_url)
            self.logger.info(f"Connected to WFS: {wfs_url}")
            return wfs
        except Exception as e:
            self.logger.error(f"Error connecting to WFS: {str(e)}")
            raise
    
    def get_wfs_features(self, wfs: WebFeatureService,
                        layer_name: str,
                        bounds: Optional[Tuple[float, float, float, float]] = None,
                        max_features: int = 1000) -> gpd.GeoDataFrame:
        """
        Get features from WFS layer.
        
        Args:
            wfs: WebFeatureService object
            layer_name: Name of layer to request
            bounds: Bounding box filter (minx, miny, maxx, maxy)
            max_features: Maximum number of features to retrieve
            
        Returns:
            GeoDataFrame with features
        """
        try:
            response = wfs.getfeature(
                typename=[layer_name],
                bbox=bounds,
                maxfeatures=max_features,
                outputFormat='geojson'
            )
            
            # Parse GeoJSON response
            import io
            gdf = gpd.read_file(io.BytesIO(response.read()))
            self.logger.info(f"Retrieved {len(gdf)} features from WFS: {layer_name}")
            return gdf
        except Exception as e:
            self.logger.error(f"Error getting WFS features {layer_name}: {str(e)}")
            raise
    
    def clip_to_region(self, gdf: gpd.GeoDataFrame,
                      region: str = "alberta") -> gpd.GeoDataFrame:
        """
        Clip geological data to regional bounds.
        
        Args:
            gdf: GeoDataFrame with geological data
            region: Region name
            
        Returns:
            Clipped GeoDataFrame
        """
        bounds = RegionalBounds.get_bounds(region)
        lat_min, lat_max, lon_min, lon_max = bounds
        
        # Create bounding box polygon
        from shapely.geometry import box
        bbox = box(lon_min, lat_min, lon_max, lat_max)
        
        # Ensure same CRS
        if gdf.crs is None:
            gdf = gdf.set_crs('EPSG:4326')
        
        # Clip to bounds
        clipped = gpd.clip(gdf, bbox)
        self.logger.info(f"Clipped to {region}: {len(clipped)} features")
        return clipped
    
    def reproject_raster(self, data: np.ndarray,
                        src_crs: str,
                        dst_crs: str,
                        src_transform: rasterio.transform.Affine,
                        src_bounds: Tuple[float, float, float, float]) -> Tuple[np.ndarray, rasterio.transform.Affine]:
        """
        Reproject raster to different CRS.
        
        Args:
            data: Input raster data
            src_crs: Source CRS
            dst_crs: Destination CRS
            src_transform: Source affine transform
            src_bounds: Source bounds (minx, miny, maxx, maxy)
            
        Returns:
            Tuple of (reprojected data, new transform)
        """
        # Calculate destination transform
        dst_transform, dst_width, dst_height = calculate_default_transform(
            src_crs, dst_crs, data.shape[1], data.shape[0], *src_bounds
        )
        
        # Create destination array
        dst_data = np.zeros((dst_height, dst_width), dtype=data.dtype)
        
        # Reproject
        reproject(
            source=data,
            destination=dst_data,
            src_transform=src_transform,
            src_crs=src_crs,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            resampling=Resampling.nearest
        )
        
        self.logger.info(f"Reprojected raster from {src_crs} to {dst_crs}")
        return dst_data, dst_transform
    
    def standardize_geology_attributes(self, gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
        """
        Standardize geological attribute names and values.
        
        Args:
            gdf: Input GeoDataFrame
            
        Returns:
            GeoDataFrame with standardized attributes
        """
        # Common attribute name mappings
        attribute_mapping = {
            'lithology': ['LITHOLOGY', 'Lithology', 'lith', 'LITH'],
            'age': ['AGE', 'Age', 'age_period', 'AGE_PERIOD'],
            'formation': ['FORMATION', 'Formation', 'form', 'FORM'],
            'group': ['GROUP', 'Group', 'grp', 'GRP'],
            'rock_type': ['ROCK_TYPE', 'RockType', 'rocktype', 'ROCK'],
            'description': ['DESC', 'Description', 'DESCR', 'description'],
        }
        
        # Rename columns to standard names
        rename_dict = {}
        for standard, variations in attribute_mapping.items():
            for col in gdf.columns:
                if col in variations:
                    rename_dict[col] = standard
        
        if rename_dict:
            gdf = gdf.rename(columns=rename_dict)
            self.logger.info(f"Standardized attributes: {rename_dict}")
        
        return gdf
    
    def create_geology_overlay_config(self, gdf: gpd.GeoDataFrame,
                                     layer_name: str = "geology") -> Dict:
        """
        Create configuration for geology overlay visualization.
        
        Args:
            gdf: GeoDataFrame with geological data
            layer_name: Name for the layer
            
        Returns:
            Configuration dictionary
        """
        config = {
            'layer_name': layer_name,
            'type': 'vector',
            'crs': str(gdf.crs) if gdf.crs else 'EPSG:4326',
            'feature_count': len(gdf),
            'attributes': list(gdf.columns),
            'bounds': gdf.total_bounds.tolist(),
            'color_by': 'lithology' if 'lithology' in gdf.columns else gdf.columns[0],
        }
        
        # Add unique values for categorical attributes
        for col in gdf.columns:
            if gdf[col].dtype == 'object':
                config[f'{col}_unique'] = gdf[col].unique().tolist()
        
        return config
    
    def save_geology_data(self, gdf: gpd.GeoDataFrame,
                         output_path: str,
                         format: str = "geojson") -> None:
        """
        Save geological data to file.
        
        Args:
            gdf: GeoDataFrame to save
            output_path: Output file path
            format: Output format (geojson, shapefile, geoparquet)
        """
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        if format == "geojson":
            gdf.to_file(output_path, driver='GeoJSON')
        elif format == "shapefile":
            gdf.to_file(output_path)
        elif format == "geoparquet":
            gdf.to_parquet(output_path)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        self.logger.info(f"Saved geology data to {output_path}")


class RegionalGeologyDatabase:
    """Database interface for regional geological maps."""
    
    def __init__(self, data_dir: str = "data/processed/geology",
                 logger: Optional[SciMLLogger] = None):
        """
        Initialize regional geology database.
        
        Args:
            data_dir: Directory containing processed geology data
            logger: Logger instance
        """
        self.data_dir = Path(data_dir)
        self.logger = logger or SciMLLogger("geology_database")
        self.file_manager = FileManager()
        self.regions = {}
        self._build_index()
    
    def _build_index(self) -> None:
        """Build index of available geological maps."""
        if not self.data_dir.exists():
            self.logger.warning(f"Data directory does not exist: {self.data_dir}")
            return
        
        for region_dir in self.data_dir.iterdir():
            if region_dir.is_dir():
                region_name = region_dir.name
                geology_files = list(region_dir.glob("*.geojson")) + \
                               list(region_dir.glob("*.shp")) + \
                               list(region_dir.glob("*.parquet"))
                
                if geology_files:
                    self.regions[region_name] = {
                        'directory': str(region_dir),
                        'files': [str(f) for f in geology_files],
                        'file_count': len(geology_files)
                    }
        
        self.logger.info(f"Built index with {len(self.regions)} regions")
    
    def get_available_regions(self) -> List[str]:
        """
        Get list of available regions.
        
        Returns:
            List of region names
        """
        return list(self.regions.keys())
    
    def load_region_geology(self, region: str) -> gpd.GeoDataFrame:
        """
        Load geological data for a region.
        
        Args:
            region: Region name
            
        Returns:
            GeoDataFrame with geological data
        """
        if region not in self.regions:
            raise ValueError(f"Region not found: {region}")
        
        region_info = self.regions[region]
        gdfs = []
        
        for file_path in region_info['files']:
            try:
                if file_path.endswith('.geojson') or file_path.endswith('.shp'):
                    gdf = gpd.read_file(file_path)
                elif file_path.endswith('.parquet'):
                    gdf = gpd.read_parquet(file_path)
                else:
                    continue
                
                gdfs.append(gdf)
            except Exception as e:
                self.logger.error(f"Error loading {file_path}: {str(e)}")
        
        if gdfs:
            combined_gdf = gpd.GeoDataFrame(pd.concat(gdfs, ignore_index=True))
            self.logger.info(f"Loaded {len(combined_gdf)} features for {region}")
            return combined_gdf
        else:
            raise ValueError(f"No valid geological data found for {region}")
    
    def get_layer_config(self, region: str, layer_name: str = "geology") -> Dict:
        """
        Get configuration for geology layer.
        
        Args:
            region: Region name
            layer_name: Layer name
            
        Returns:
            Layer configuration dictionary
        """
        gdf = self.load_region_geology(region)
        loader = GeologyMapLoader(self.logger)
        return loader.create_geology_overlay_config(gdf, layer_name)


def load_regional_geology(region: str = "athabasca",
                         service_name: str = 'gsc_wms',
                         output_dir: str = "data/processed/geology",
                         logger: Optional[SciMLLogger] = None) -> RegionalGeologyDatabase:
    """
    Convenience function to load regional geology from WMS/WFS.
    
    Args:
        region: Region name
        service_name: WMS/WFS service name
        output_dir: Output directory for processed data
        logger: Logger instance
        
    Returns:
        RegionalGeologyDatabase instance
    """
    loader = GeologyMapLoader(logger)
    
    # Get regional bounds
    bounds = RegionalBounds.get_bounds(region)
    lat_min, lat_max, lon_min, lon_max = bounds
    bbox = (lon_min, lat_min, lon_max, lat_max)
    
    # Try WFS first for vector data
    try:
        wfs = loader.connect_wfs()
        gdf = loader.get_wfs_features(wfs, 'GSC:Geology', bbox)
    except:
        # Fall back to WMS
        wms = loader.connect_wms(service_name)
        img_data = loader.get_wms_layer(wms, 'GSC:Geology', bbox)
        
        # Save WMS image
        output_path = Path(output_dir) / region / f"{region}_geology.png"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'wb') as f:
            f.write(img_data)
        
        logger.info(f"Saved WMS image to {output_path}")
        return RegionalGeologyDatabase(output_dir, logger)
    
    # Process vector data
    gdf = loader.standardize_geology_attributes(gdf)
    gdf = loader.clip_to_region(gdf, region)
    
    # Save processed data
    output_path = Path(output_dir) / region / f"{region}_geology.geojson"
    loader.save_geology_data(gdf, str(output_path), format="geojson")
    
    return RegionalGeologyDatabase(output_dir, logger)
