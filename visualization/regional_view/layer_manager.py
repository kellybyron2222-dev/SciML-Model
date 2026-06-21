"""
Layer manager for regional view visualization.
Manages multiple data layers (geology, gravity, EM, wells, seismic) for overlay on 3D terrain.
"""

import numpy as np
import pandas as pd
import geopandas as gpd
import xarray as xr
import plotly.graph_objects as go
from typing import Dict, List, Optional, Tuple, Union
import json

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.logging import SciMLLogger


class LayerManager:
    """Manage and visualize multiple data layers for regional view."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize layer manager.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("layer_manager")
        self.layers = {}
        self.layer_order = []
    
    def add_layer(self, layer_name: str,
                 layer_data: Union[pd.DataFrame, gpd.GeoDataFrame, np.ndarray, xr.Dataset],
                 layer_type: str,
                 visible: bool = True,
                 opacity: float = 1.0,
                 **kwargs) -> None:
        """
        Add a data layer to the manager.
        
        Args:
            layer_name: Name of the layer
            layer_data: Layer data
            layer_type: Type of layer ('geology', 'gravity', 'em', 'wells', 'seismic', 'lidar')
            visible: Whether layer is initially visible
            opacity: Layer opacity (0-1)
            **kwargs: Additional layer-specific parameters
        """
        self.layers[layer_name] = {
            'data': layer_data,
            'type': layer_type,
            'visible': visible,
            'opacity': opacity,
            'params': kwargs
        }
        
        if layer_name not in self.layer_order:
            self.layer_order.append(layer_name)
        
        self.logger.info(f"Added layer: {layer_name} ({layer_type})")
    
    def remove_layer(self, layer_name: str) -> None:
        """
        Remove a layer from the manager.
        
        Args:
            layer_name: Name of layer to remove
        """
        if layer_name in self.layers:
            del self.layers[layer_name]
            self.layer_order.remove(layer_name)
            self.logger.info(f"Removed layer: {layer_name}")
    
    def set_layer_visibility(self, layer_name: str, visible: bool) -> None:
        """
        Set layer visibility.
        
        Args:
            layer_name: Name of layer
            visible: Visibility status
        """
        if layer_name in self.layers:
            self.layers[layer_name]['visible'] = visible
            self.logger.info(f"Set {layer_name} visibility to {visible}")
    
    def set_layer_opacity(self, layer_name: str, opacity: float) -> None:
        """
        Set layer opacity.
        
        Args:
            layer_name: Name of layer
            opacity: Opacity value (0-1)
        """
        if layer_name in self.layers:
            self.layers[layer_name]['opacity'] = np.clip(opacity, 0, 1)
            self.logger.info(f"Set {layer_name} opacity to {opacity}")
    
    def get_layer(self, layer_name: str) -> Optional[Dict]:
        """
        Get layer information.
        
        Args:
            layer_name: Name of layer
            
        Returns:
            Layer dictionary or None
        """
        return self.layers.get(layer_name)
    
    def list_layers(self) -> List[str]:
        """
        Get list of all layers.
        
        Returns:
            List of layer names
        """
        return self.layer_order.copy()
    
    def create_geology_layer(self, gdf: gpd.GeoDataFrame,
                            color_by: str = 'lithology',
                            opacity: float = 0.7) -> go.Choroplethmapbox:
        """
        Create geology layer for map visualization.
        
        Args:
            gdf: GeoDataFrame with geological data
            color_by: Column to use for coloring
            opacity: Layer opacity
            
        Returns:
            Plotly Choroplethmapbox object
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
            colorbar=dict(title=color_by)
        )
        
        self.logger.info(f"Created geology layer colored by {color_by}")
        return choropleth
    
    def create_well_layer(self, well_data: pd.DataFrame,
                         lon_col: str = 'longitude',
                         lat_col: str = 'latitude',
                         color_by: Optional[str] = None,
                         marker_size: int = 8) -> go.Scattermapbox:
        """
        Create well location layer for map visualization.
        
        Args:
            well_data: DataFrame with well locations
            lon_col: Longitude column name
            lat_col: Latitude column name
            color_by: Column name for color mapping
            marker_size: Marker size
            
        Returns:
            Plotly Scattermapbox object
        """
        scatter = go.Scattermapbox(
            lat=well_data[lat_col],
            lon=well_data[lon_col],
            mode='markers',
            marker=dict(
                size=marker_size,
                color=well_data[color_by] if color_by else 'red',
                colorscale='Viridis' if color_by else None,
                showscale=bool(color_by),
                colorbar=dict(title=color_by) if color_by else None,
                symbol='diamond'
            ),
            text=well_data.index,
            hovertemplate='<b>%{text}</b><br>' +
                         'Lat: %{lat:.4f}<br>' +
                         'Lon: %{lon:.4f}<extra></extra>',
            name='Wells'
        )
        
        self.logger.info(f"Created well layer with {len(well_data)} wells")
        return scatter
    
    def create_gravity_layer(self, gravity_data: np.ndarray,
                            x_coords: np.ndarray,
                            y_coords: np.ndarray,
                            opacity: float = 0.6,
                            colorscale: str = 'Viridis') -> go.Heatmap:
        """
        Create gravity anomaly layer.
        
        Args:
            gravity_data: 2D gravity data array
            x_coords: X coordinate array
            y_coords: Y coordinate array
            opacity: Layer opacity
            colorscale: Plotly colorscale
            
        Returns:
            Plotly Heatmap object
        """
        heatmap = go.Heatmap(
            z=gravity_data,
            x=x_coords,
            y=y_coords,
            colorscale=colorscale,
            opacity=opacity,
            colorbar=dict(title='Gravity Anomaly (mGal)'),
            showscale=True
        )
        
        self.logger.info("Created gravity layer")
        return heatmap
    
    def create_em_layer(self, em_data: np.ndarray,
                       x_coords: np.ndarray,
                       y_coords: np.ndarray,
                       opacity: float = 0.6,
                       colorscale: str = 'Plasma') -> go.Heatmap:
        """
        Create EM conductivity layer.
        
        Args:
            em_data: 2D EM data array
            x_coords: X coordinate array
            y_coords: Y coordinate array
            opacity: Layer opacity
            colorscale: Plotly colorscale
            
        Returns:
            Plotly Heatmap object
        """
        heatmap = go.Heatmap(
            z=em_data,
            x=x_coords,
            y=y_coords,
            colorscale=colorscale,
            opacity=opacity,
            colorbar=dict(title='Conductivity (mS/m)'),
            showscale=True
        )
        
        self.logger.info("Created EM layer")
        return heatmap
    
    def create_seismic_layer(self, seismic_data: np.ndarray,
                            x_coords: np.ndarray,
                            y_coords: np.ndarray,
                            opacity: float = 0.8,
                            colorscale: str = 'RdBu') -> go.Heatmap:
        """
        Create seismic amplitude layer.
        
        Args:
            seismic_data: 2D seismic data array
            x_coords: X coordinate array
            y_coords: Y coordinate array
            opacity: Layer opacity
            colorscale: Plotly colorscale
            
        Returns:
            Plotly Heatmap object
        """
        heatmap = go.Heatmap(
            z=seismic_data,
            x=x_coords,
            y=y_coords,
            colorscale=colorscale,
            opacity=opacity,
            zmid=0,  # Center colormap at 0
            colorbar=dict(title='Amplitude'),
            showscale=True
        )
        
        self.logger.info("Created seismic layer")
        return heatmap
    
    def create_lidar_layer(self, lidar_data: np.ndarray,
                          x_coords: np.ndarray,
                          y_coords: np.ndarray,
                          opacity: float = 0.5,
                          colorscale: str = 'Terrain') -> go.Heatmap:
        """
        Create LiDAR elevation layer.
        
        Args:
            lidar_data: 2D LiDAR data array
            x_coords: X coordinate array
            y_coords: Y coordinate array
            opacity: Layer opacity
            colorscale: Plotly colorscale
            
        Returns:
            Plotly Heatmap object
        """
        heatmap = go.Heatmap(
            z=lidar_data,
            x=x_coords,
            y=y_coords,
            colorscale=colorscale,
            opacity=opacity,
            colorbar=dict(title='Elevation (m)'),
            showscale=True
        )
        
        self.logger.info("Created LiDAR layer")
        return heatmap
    
    def create_combined_map(self, center: Optional[Tuple[float, float]] = None,
                          zoom: int = 6,
                          height: int = 800) -> go.Figure:
        """
        Create combined map with all visible layers.
        
        Args:
            center: Map center (lat, lon)
            zoom: Map zoom level
            height: Figure height
            
        Returns:
            Plotly Figure object
        """
        fig = go.Figure()
        
        # Add visible layers in order
        for layer_name in self.layer_order:
            layer = self.layers[layer_name]
            
            if not layer['visible']:
                continue
            
            layer_type = layer['type']
            data = layer['data']
            params = layer['params']
            opacity = layer['opacity']
            
            try:
                if layer_type == 'geology':
                    if isinstance(data, gpd.GeoDataFrame):
                        trace = self.create_geology_layer(
                            data,
                            color_by=params.get('color_by', 'lithology'),
                            opacity=opacity
                        )
                        fig.add_trace(trace)
                
                elif layer_type == 'wells':
                    if isinstance(data, pd.DataFrame):
                        trace = self.create_well_layer(
                            data,
                            lon_col=params.get('lon_col', 'longitude'),
                            lat_col=params.get('lat_col', 'latitude'),
                            color_by=params.get('color_by'),
                            marker_size=params.get('marker_size', 8)
                        )
                        fig.add_trace(trace)
                
                elif layer_type in ['gravity', 'em', 'seismic', 'lidar']:
                    if isinstance(data, (np.ndarray, xr.Dataset)):
                        if isinstance(data, xr.Dataset):
                            # Extract data array
                            data_var = list(data.data_vars.keys())[0]
                            data_array = data[data_var].values
                            x_coords = data.coords['x'].values
                            y_coords = data.coords['y'].values
                        else:
                            data_array = data
                            x_coords = params.get('x_coords', np.arange(data.shape[1]))
                            y_coords = params.get('y_coords', np.arange(data.shape[0]))
                        
                        if layer_type == 'gravity':
                            trace = self.create_gravity_layer(
                                data_array, x_coords, y_coords, opacity,
                                colorscale=params.get('colorscale', 'Viridis')
                            )
                        elif layer_type == 'em':
                            trace = self.create_em_layer(
                                data_array, x_coords, y_coords, opacity,
                                colorscale=params.get('colorscale', 'Plasma')
                            )
                        elif layer_type == 'seismic':
                            trace = self.create_seismic_layer(
                                data_array, x_coords, y_coords, opacity,
                                colorscale=params.get('colorscale', 'RdBu')
                            )
                        elif layer_type == 'lidar':
                            trace = self.create_lidar_layer(
                                data_array, x_coords, y_coords, opacity,
                                colorscale=params.get('colorscale', 'Terrain')
                            )
                        
                        fig.add_trace(trace)
            
            except Exception as e:
                self.logger.error(f"Error creating layer {layer_name}: {str(e)}")
                continue
        
        # Set layout
        if center is None:
            center = (55.5, -115.0)  # Default to Western Canada center
        
        fig.update_layout(
            mapbox=dict(
                style='open-street-map',
                center=dict(lat=center[0], lon=center[1]),
                zoom=zoom,
                layers=[]
            ),
            height=height,
            margin=dict(l=0, r=0, t=50, b=0),
            title='Regional Multi-Layer View'
        )
        
        self.logger.info("Created combined map with visible layers")
        return fig
    
    def export_layer_config(self, output_path: str) -> None:
        """
        Export layer configuration to JSON file.
        
        Args:
            output_path: Output JSON file path
        """
        config = {
            'layers': {}
        }
        
        for layer_name, layer in self.layers.items():
            config['layers'][layer_name] = {
                'type': layer['type'],
                'visible': layer['visible'],
                'opacity': layer['opacity'],
                'params': layer['params']
            }
        
        with open(output_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        self.logger.info(f"Exported layer config to {output_path}")
    
    def import_layer_config(self, config_path: str) -> None:
        """
        Import layer configuration from JSON file.
        
        Args:
            config_path: Input JSON file path
        """
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        for layer_name, layer_config in config['layers'].items():
            if layer_name in self.layers:
                self.layers[layer_name]['visible'] = layer_config['visible']
                self.layers[layer_name]['opacity'] = layer_config['opacity']
                self.layers[layer_name]['params'].update(layer_config['params'])
        
        self.logger.info(f"Imported layer config from {config_path}")
