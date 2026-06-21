"""
Geology overlay module for regional view visualization.
Handles geological map overlays and integration with terrain visualization.
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import xarray as xr
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Tuple, Union
import requests
from PIL import Image
import io

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.logging import SciMLLogger
from utils.coordinates import CoordinateTransformer, RegionalBounds


class GeologyOverlay:
    """Overlay geological maps on regional terrain view."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize geology overlay.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("geology_overlay")
        self.coord_transformer = CoordinateTransformer()
    
    def load_geology_shapefile(self, file_path: str) -> gpd.GeoDataFrame:
        """
        Load geological map from shapefile.
        
        Args:
            file_path: Path to shapefile
            
        Returns:
            GeoDataFrame with geological data
        """
        gdf = gpd.read_file(file_path)
        self.logger.info(f"Loaded geology shapefile: {file_path}")
        return gdf
    
    def load_geology_from_wms(self, wms_url: str,
                             layer_name: str,
                             bounds: Tuple[float, float, float, float],
                             width: int = 1024,
                             height: int = 1024) -> Image.Image:
        """
        Load geological map from WMS service.
        
        Args:
            wms_url: WMS service URL
            layer_name: Layer name
            bounds: Bounding box (minx, miny, maxx, maxy)
            width: Image width
            height: Image height
            
        Returns:
            PIL Image
        """
        from owslib.wms import WebMapService
        
        wms = WebMapService(wms_url)
        
        img = wms.getmap(
            layers=[layer_name],
            styles=[],
            srs='EPSG:4326',
            bbox=bounds,
            size=(width, height),
            format='image/png',
            transparent=True
        )
        
        image = Image.open(io.BytesIO(img.read()))
        
        self.logger.info(f"Loaded geology from WMS: {layer_name}")
        return image
    
    def clip_geology_to_region(self, gdf: gpd.GeoDataFrame,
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
        
        self.logger.info(f"Clipped geology to {region}: {len(clipped)} features")
        return clipped
    
    def create_geology_surface(self, gdf: gpd.GeoDataFrame,
                             value_col: str = 'lithology',
                             resolution: float = 0.01) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Rasterize geological data to surface for 3D overlay.
        
        Args:
            gdf: GeoDataFrame with geological data
            value_col: Column to rasterize
            resolution: Grid resolution in degrees
            
        Returns:
            Tuple of (raster_data, x_coords, y_coords)
        """
        from rasterio.features import rasterize
        from shapely.geometry import mapping
        
        # Get bounds
        bounds = gdf.total_bounds
        x_min, y_min, x_max, y_max = bounds
        
        # Create grid
        x_coords = np.arange(x_min, x_max + resolution, resolution)
        y_coords = np.arange(y_min, y_max + resolution, resolution)
        
        # Create transform
        from rasterio.transform import from_bounds
        transform = from_bounds(x_min, y_min, x_max, y_max, 
                              len(x_coords), len(y_coords))
        
        # Rasterize
        shapes = [(geom, value) for geom, value in 
                 zip(gdf.geometry, gdf[value_col])]
        
        raster = rasterize(
            shapes,
            out_shape=(len(y_coords), len(x_coords)),
            transform=transform,
            fill=0,
            dtype=np.float32
        )
        
        self.logger.info(f"Rasterized geology to {raster.shape}")
        return raster, x_coords, y_coords
    
    def create_geology_texture(self, gdf: gpd.GeoDataFrame,
                              value_col: str = 'lithology',
                              width: int = 1024,
                              height: int = 1024) -> np.ndarray:
        """
        Create texture image from geological data.
        
        Args:
            gdf: GeoDataFrame with geological data
            value_col: Column to use for coloring
            width: Image width
            height: Image height
            
        Returns:
            RGB image array
        """
        # Rasterize geology
        raster, x_coords, y_coords = self.create_geology_surface(
            gdf, value_col, resolution=0.01
        )
        
        # Create color mapping
        unique_values = np.unique(raster[raster > 0])
        color_map = {}
        
        for i, value in enumerate(unique_values):
            # Generate distinct colors
            color = plt.cm.tab20(i / len(unique_values))
            color_map[value] = (int(color[0]*255), int(color[1]*255), int(color[2]*255))
        
        # Create RGB image
        rgb_image = np.zeros((height, width, 3), dtype=np.uint8)
        
        # Resize raster to image size
        from scipy.ndimage import zoom
        zoom_factor = (height / raster.shape[0], width / raster.shape[1])
        raster_resized = zoom(raster, zoom_factor, order=0)
        
        # Apply colors
        for value, color in color_map.items():
            mask = raster_resized == value
            rgb_image[mask] = color
        
        self.logger.info(f"Created geology texture: {rgb_image.shape}")
        return rgb_image
    
    def overlay_geology_on_terrain(self, terrain_surface: go.Surface,
                                   geology_texture: np.ndarray,
                                   opacity: float = 0.7) -> go.Surface:
        """
        Overlay geology texture on terrain surface.
        
        Args:
            terrain_surface: Plotly Surface object for terrain
            geology_texture: RGB texture image
            opacity: Overlay opacity
            
        Returns:
            Plotly Surface object with geology overlay
        """
        # Create surface with texture
        surface = go.Surface(
            x=terrain_surface.x,
            y=terrain_surface.y,
            z=terrain_surface.z,
            surfacecolor=geology_texture,
            colorscale='Viridis',
            opacity=opacity,
            showscale=False
        )
        
        self.logger.info("Created geology overlay on terrain")
        return surface
    
    def create_geology_legend(self, gdf: gpd.GeoDataFrame,
                            value_col: str = 'lithology') -> Dict:
        """
        Create legend for geological map.
        
        Args:
            gdf: GeoDataFrame with geological data
            value_col: Column to use for legend
            
        Returns:
            Dictionary with legend information
        """
        unique_values = gdf[value_col].unique()
        
        legend = {
            'title': value_col,
            'items': []
        }
        
        for i, value in enumerate(unique_values):
            color = plt.cm.tab20(i / len(unique_values))
            legend['items'].append({
                'value': str(value),
                'color': f'rgb({int(color[0]*255)}, {int(color[1]*255)}, {int(color[2]*255)})'
            })
        
        self.logger.info(f"Created legend with {len(legend['items'])} items")
        return legend
    
    def add_geology_to_map(self, fig: go.Figure,
                          gdf: gpd.GeoDataFrame,
                          color_by: str = 'lithology',
                          opacity: float = 0.7) -> go.Figure:
        """
        Add geological data to map figure.
        
        Args:
            fig: Plotly Figure object
            gdf: GeoDataFrame with geological data
            color_by: Column to use for coloring
            opacity: Layer opacity
            
        Returns:
            Updated Figure object
        """
        # Convert to GeoJSON
        geojson = gdf.__geo_interface__
        
        # Create choropleth
        choropleth = go.Choroplethmapbox(
            geojson=geojson,
            locations=gdf.index,
            z=gdf[color_by] if color_by in gdf.columns else range(len(gdf)),
            colorscale='Viridis',
            opacity=opacity,
            marker_line_width=0.5,
            marker_line_color='white',
            colorbar=dict(title=color_by),
            name='Geology'
        )
        
        fig.add_trace(choropleth)
        
        self.logger.info(f"Added geology to map: {len(gdf)} features")
        return fig
    
    def create_stratigraphic_column(self, gdf: gpd.GeoDataFrame,
                                   location: Tuple[float, float],
                                   buffer: float = 0.1) -> go.Figure:
        """
        Create stratigraphic column for a location.
        
        Args:
            gdf: GeoDataFrame with geological data
            location: (lat, lon) of location
            buffer: Buffer around location in degrees
            
        Returns:
            Plotly Figure with stratigraphic column
        """
        from shapely.geometry import Point
        
        # Create buffer around location
        point = Point(location[1], location[0])
        buffer_geom = point.buffer(buffer)
        
        # Filter geology within buffer
        buffered_gdf = gdf[gdf.intersects(buffer_geom)]
        
        if len(buffered_gdf) == 0:
            self.logger.warning("No geology found at location")
            return go.Figure()
        
        # Create stratigraphic column (simplified)
        fig = go.Figure()
        
        for i, row in buffered_gdf.iterrows():
            fig.add_trace(go.Bar(
                x=[str(row['lithology'])] if 'lithology' in row else [str(i)],
                y=[1],
                name=str(row['lithology']) if 'lithology' in row else str(i),
                marker_color=plt.cm.tab20(i / len(buffered_gdf))
            ))
        
        fig.update_layout(
            title=f'Stratigraphic Column at {location}',
            xaxis=dict(title='Lithology'),
            yaxis=dict(showticklabels=False),
            height=400,
            barmode='stack'
        )
        
        self.logger.info("Created stratigraphic column")
        return fig
    
    def export_geology_overlay(self, gdf: gpd.GeoDataFrame,
                              output_path: str,
                              format: str = 'geojson') -> None:
        """
        Export geological overlay to file.
        
        Args:
            gdf: GeoDataFrame with geological data
            output_path: Output file path
            format: Output format ('geojson', 'shapefile')
        """
        if format == 'geojson':
            gdf.to_file(output_path, driver='GeoJSON')
        elif format == 'shapefile':
            gdf.to_file(output_path)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        self.logger.info(f"Exported geology overlay to {output_path}")
