"""
3D terrain visualization for regional view (Google Earth-like).
Handles 3D terrain rendering with elevation data from LiDAR.
"""

import numpy as np
import pandas as pd
import xarray as xr
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Tuple, Union
import warnings

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.logging import SciMLLogger


class Terrain3DVisualizer:
    """Visualize 3D terrain data for regional view."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize 3D terrain visualizer.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("terrain_3d_visualizer")
    
    def create_terrain_surface(self, elevation_data: np.ndarray,
                             x_coords: np.ndarray,
                             y_coords: np.ndarray,
                             color_scale: str = 'terrain',
                             elevation_exaggeration: float = 1.5) -> go.Surface:
        """
        Create 3D terrain surface plot.
        
        Args:
            elevation_data: 2D elevation array
            x_coords: X coordinate array
            y_coords: Y coordinate array
            color_scale: Plotly color scale name
            elevation_exaggeration: Exaggeration factor for elevation
            
        Returns:
            Plotly Surface object
        """
        # Apply elevation exaggeration
        z_data = elevation_data * elevation_exaggeration
        
        surface = go.Surface(
            x=x_coords,
            y=y_coords,
            z=z_data,
            colorscale=color_scale,
            colorbar=dict(title='Elevation (m)'),
            contours=dict(
                z=dict(
                    show=True,
                    usecolormap=True,
                    highlightcolor="limegreen",
                    project=dict(z=True)
                )
            ),
            lighting=dict(
                ambient=0.4,
                diffuse=0.8,
                fresnel=0.2,
                specular=0.5,
                roughness=0.5
            )
        )
        
        self.logger.info("Created 3D terrain surface")
        return surface
    
    def create_hillshade(self, elevation_data: np.ndarray,
                        azimuth: float = 315,
                        altitude: float = 45) -> np.ndarray:
        """
        Calculate hillshade from elevation data.
        
        Args:
            elevation_data: 2D elevation array
            azimuth: Light azimuth angle in degrees
            altitude: Light altitude angle in degrees
            
        Returns:
            Hillshade array
        """
        from scipy.ndimage import gaussian_filter
        
        # Smooth elevation data
        smoothed = gaussian_filter(elevation_data, sigma=1)
        
        # Calculate gradients
        dy, dx = np.gradient(smoothed)
        
        # Convert to radians
        azimuth_rad = np.deg2rad(azimuth)
        altitude_rad = np.deg2rad(altitude)
        
        # Calculate hillshade
        slope = np.arctan(np.sqrt(dx**2 + dy**2))
        aspect = np.arctan2(-dy, dx)
        
        hillshade = np.sin(altitude_rad) * np.sin(slope) + \
                   np.cos(altitude_rad) * np.cos(slope) * \
                   np.cos(azimuth_rad - aspect)
        
        hillshade = np.clip(hillshade, 0, 1)
        
        self.logger.info("Calculated hillshade")
        return hillshade
    
    def create_terrain_with_hillshade(self, elevation_data: np.ndarray,
                                    x_coords: np.ndarray,
                                    y_coords: np.ndarray,
                                    color_scale: str = 'terrain') -> go.Surface:
        """
        Create terrain surface with hillshade shading.
        
        Args:
            elevation_data: 2D elevation array
            x_coords: X coordinate array
            y_coords: Y coordinate array
            color_scale: Plotly color scale name
            
        Returns:
            Plotly Surface object with hillshade
        """
        # Calculate hillshade
        hillshade = self.create_hillshade(elevation_data)
        
        # Create surface with hillshade as lighting
        surface = go.Surface(
            x=x_coords,
            y=y_coords,
            z=elevation_data,
            colorscale=color_scale,
            colorbar=dict(title='Elevation (m)'),
            surfacecolor=hillshade,
            colorscale=color_scale,
            cmin=0,
            cmax=1,
            lighting=dict(
                ambient=0.0,
                diffuse=0.0,
                fresnel=0.0,
                specular=0.0,
                roughness=1.0
            )
        )
        
        self.logger.info("Created terrain with hillshade")
        return surface
    
    def create_3d_scatter(self, points: pd.DataFrame,
                         x_col: str = 'x',
                         y_col: str = 'y',
                         z_col: str = 'z',
                         color_col: Optional[str] = None,
                         marker_size: int = 5,
                         marker_symbol: str = 'circle') -> go.Scatter3d:
        """
        Create 3D scatter plot for point data.
        
        Args:
            points: DataFrame with point coordinates
            x_col: X coordinate column name
            y_col: Y coordinate column name
            z_col: Z coordinate column name
            color_col: Column name for color mapping
            marker_size: Marker size
            marker_symbol: Marker symbol
            
        Returns:
            Plotly Scatter3d object
        """
        scatter = go.Scatter3d(
            x=points[x_col],
            y=points[y_col],
            z=points[z_col],
            mode='markers',
            marker=dict(
                size=marker_size,
                symbol=marker_symbol,
                color=points[color_col] if color_col else 'blue',
                colorscale='Viridis' if color_col else None,
                showscale=bool(color_col),
                colorbar=dict(title=color_col) if color_col else None
            ),
            text=points.index if color_col is None else points[color_col],
            hovertemplate='<b>%{text}</b><br>' +
                         'X: %{x:.2f}<br>' +
                         'Y: %{y:.2f}<br>' +
                         'Z: %{z:.2f}<extra></extra>'
        )
        
        self.logger.info(f"Created 3D scatter with {len(points)} points")
        return scatter
    
    def create_regional_view(self, elevation_data: np.ndarray,
                           x_coords: np.ndarray,
                           y_coords: np.ndarray,
                           overlays: Optional[Dict[str, go.Trace]] = None,
                           camera: Optional[Dict] = None) -> go.Figure:
        """
        Create complete regional 3D view with terrain and overlays.
        
        Args:
            elevation_data: 2D elevation array
            x_coords: X coordinate array
            y_coords: Y coordinate array
            overlays: Dictionary of overlay traces
            camera: Camera position dictionary
            
        Returns:
            Plotly Figure object
        """
        fig = go.Figure()
        
        # Add terrain surface
        terrain = self.create_terrain_with_hillshade(elevation_data, x_coords, y_coords)
        fig.add_trace(terrain)
        
        # Add overlays if provided
        if overlays:
            for name, trace in overlays.items():
                fig.add_trace(trace)
        
        # Set layout
        if camera is None:
            camera = dict(
                eye=dict(x=1.5, y=1.5, z=1.5),
                center=dict(x=0, y=0, z=0),
                up=dict(x=0, y=0, z=1)
            )
        
        fig.update_layout(
            scene=dict(
                xaxis=dict(title='Longitude'),
                yaxis=dict(title='Latitude'),
                zaxis=dict(title='Elevation (m)'),
                camera=camera,
                aspectmode='data'
            ),
            title='Regional 3D Terrain View',
            height=800,
            margin=dict(l=0, r=0, t=50, b=0)
        )
        
        self.logger.info("Created regional 3D view")
        return fig
    
    def add_well_locations(self, fig: go.Figure,
                         well_data: pd.DataFrame,
                         lon_col: str = 'longitude',
                         lat_col: str = 'latitude',
                         elevation_col: Optional[str] = None) -> go.Figure:
        """
        Add well locations to 3D terrain view.
        
        Args:
            fig: Plotly Figure object
            well_data: DataFrame with well locations
            lon_col: Longitude column name
            lat_col: Latitude column name
            elevation_col: Elevation column name (optional)
            
        Returns:
            Updated Figure object
        """
        if elevation_col and elevation_col in well_data.columns:
            z_values = well_data[elevation_col]
        else:
            # Interpolate elevation from terrain if not provided
            z_values = np.zeros(len(well_data))
        
        scatter = go.Scatter3d(
            x=well_data[lon_col],
            y=well_data[lat_col],
            z=z_values,
            mode='markers',
            marker=dict(
                size=8,
                color='red',
                symbol='diamond',
                line=dict(color='black', width=1)
            ),
            name='Wells',
            text=well_data.index,
            hovertemplate='<b>%{text}</b><br>' +
                         'Lon: %{x:.4f}<br>' +
                         'Lat: %{y:.4f}<br>' +
                         'Elev: %{z:.1f} m<extra></extra>'
        )
        
        fig.add_trace(scatter)
        self.logger.info(f"Added {len(well_data)} well locations")
        return fig
    
    def create_elevation_profile(self, elevation_data: np.ndarray,
                               x_coords: np.ndarray,
                               y_coords: np.ndarray,
                               profile_points: List[Tuple[float, float]]) -> go.Figure:
        """
        Create elevation profile along a path.
        
        Args:
            elevation_data: 2D elevation array
            x_coords: X coordinate array
            y_coords: Y coordinate array
            profile_points: List of (x, y) points defining the path
            
        Returns:
            Plotly Figure object with elevation profile
        """
        from scipy.interpolate import interp2d
        
        # Create interpolation function
        interp_func = interp2d(x_coords, y_coords, elevation_data, kind='linear')
        
        # Interpolate elevation along profile
        profile_x = [p[0] for p in profile_points]
        profile_y = [p[1] for p in profile_points]
        profile_z = [interp_func(p[0], p[1])[0] for p in profile_points]
        
        # Calculate cumulative distance
        distances = [0]
        for i in range(1, len(profile_points)):
            dx = profile_x[i] - profile_x[i-1]
            dy = profile_y[i] - profile_y[i-1]
            distance = np.sqrt(dx**2 + dy**2)
            distances.append(distances[-1] + distance)
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=distances,
            y=profile_z,
            mode='lines+markers',
            name='Elevation Profile',
            line=dict(color='blue', width=2),
            marker=dict(size=6)
        ))
        
        fig.update_layout(
            title='Elevation Profile',
            xaxis=dict(title='Distance (m)'),
            yaxis=dict(title='Elevation (m)'),
            height=400
        )
        
        self.logger.info("Created elevation profile")
        return fig
    
    def export_to_html(self, fig: go.Figure, output_path: str) -> None:
        """
        Export figure to HTML file.
        
        Args:
            fig: Plotly Figure object
            output_path: Output HTML file path
        """
        fig.write_html(output_path)
        self.logger.info(f"Exported figure to {output_path}")
