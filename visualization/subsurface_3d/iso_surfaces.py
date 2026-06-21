"""
Iso-surface visualization for 3D subsurface data.
Handles extraction and visualization of iso-surfaces from volumetric data.
"""

import numpy as np
import pandas as pd
import xarray as xr
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Tuple, Union
from skimage import measure

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.logging import SciMLLogger


class IsoSurfaceVisualizer:
    """Extract and visualize iso-surfaces from 3D data."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize iso-surface visualizer.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("iso_surface_visualizer")
    
    def extract_iso_surface(self, volume_data: np.ndarray,
                           iso_value: float,
                           x_coords: np.ndarray,
                           y_coords: np.ndarray,
                           z_coords: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Extract iso-surface using marching cubes algorithm.
        
        Args:
            volume_data: 3D data array (z, y, x)
            iso_value: Value for iso-surface
            x_coords: X coordinate array
            y_coords: Y coordinate array
            z_coords: Z coordinate array
            
        Returns:
            Tuple of (x, y, z) coordinate arrays for iso-surface
        """
        # Use marching cubes to extract iso-surface
        verts, faces, normals, values = measure.marching_cubes(
            volume_data, 
            level=iso_value
        )
        
        # Convert vertex indices to coordinates
        # Note: marching cubes returns indices, need to convert to actual coordinates
        # This is a simplified conversion
        x_size = len(x_coords)
        y_size = len(y_coords)
        z_size = len(z_coords)
        
        x_surf = verts[:, 2] / x_size * (x_coords.max() - x_coords.min()) + x_coords.min()
        y_surf = verts[:, 1] / y_size * (y_coords.max() - y_coords.min()) + y_coords.min()
        z_surf = verts[:, 0] / z_size * (z_coords.max() - z_coords.min()) + z_coords.min()
        
        self.logger.info(f"Extracted iso-surface at value {iso_value}: {len(x_surf)} vertices")
        return x_surf, y_surf, z_surf
    
    def plot_iso_surface(self, volume_data: np.ndarray,
                        iso_values: List[float],
                        x_coords: np.ndarray,
                        y_coords: np.ndarray,
                        z_coords: np.ndarray,
                        colorscale: str = 'Viridis',
                        opacity: float = 0.6) -> go.Figure:
        """
        Plot multiple iso-surfaces.
        
        Args:
            volume_data: 3D data array (z, y, x)
            iso_values: List of iso-surface values
            x_coords: X coordinate array
            y_coords: Y coordinate array
            z_coords: Z coordinate array
            colorscale: Plotly colorscale
            opacity: Surface opacity
            
        Returns:
            Plotly Figure object
        """
        fig = go.Figure()
        
        # Downsample if too large
        max_size = 50
        volume_plot = volume_data.copy()
        x_plot = x_coords.copy()
        y_plot = y_coords.copy()
        z_plot = z_coords.copy()
        
        if volume_plot.shape[0] > max_size:
            skip = volume_plot.shape[0] // max_size
            volume_plot = volume_plot[::skip, :, :]
            z_plot = z_plot[::skip]
        
        if volume_plot.shape[1] > max_size:
            skip = volume_plot.shape[1] // max_size
            volume_plot = volume_plot[:, ::skip, :]
            y_plot = y_plot[::skip]
        
        if volume_plot.shape[2] > max_size:
            skip = volume_plot.shape[2] // max_size
            volume_plot = volume_plot[:, :, ::skip]
            x_plot = x_plot[::skip]
        
        # Create meshgrid for coordinates
        xx, yy, zz = np.meshgrid(x_plot, y_plot, z_plot, indexing='ij')
        
        # Add iso-surfaces
        for i, value in enumerate(iso_values):
            fig.add_trace(go.Isosurface(
                x=xx,
                y=yy,
                z=zz,
                value=volume_plot,
                isomin=value,
                isomax=value,
                opacity=opacity,
                surface_count=1,
                colorscale=colorscale,
                showscale=(i == 0),
                colorbar=dict(title='Value') if i == 0 else None,
                name=f'Iso-surface {value:.2f}'
            ))
        
        fig.update_layout(
            title='Iso-Surfaces',
            scene=dict(
                xaxis=dict(title='X (m)'),
                yaxis=dict(title='Y (m)'),
                zaxis=dict(title='Z (m)'),
                aspectmode='data'
            ),
            height=800
        )
        
        self.logger.info(f"Plotted {len(iso_values)} iso-surfaces")
        return fig
    
    def plot_porosity_iso_surfaces(self, volume_data: np.ndarray,
                                  x_coords: np.ndarray,
                                  y_coords: np.ndarray,
                                  z_coords: np.ndarray,
                                  porosity_thresholds: List[float] = None,
                                  colorscale: str = 'Jet') -> go.Figure:
        """
        Plot porosity iso-surfaces for reservoir characterization.
        
        Args:
            volume_data: 3D porosity array (z, y, x)
            x_coords: X coordinate array
            y_coords: Y coordinate array
            z_coords: Z coordinate array
            porosity_thresholds: List of porosity thresholds
            colorscale: Plotly colorscale
            
        Returns:
            Plotly Figure object
        """
        if porosity_thresholds is None:
            porosity_thresholds = [0.1, 0.15, 0.2, 0.25]
        
        fig = self.plot_iso_surface(
            volume_data, porosity_thresholds,
            x_coords, y_coords, z_coords,
            colorscale=colorscale, opacity=0.5
        )
        
        fig.update_layout(title='Porosity Iso-Surfaces')
        
        self.logger.info("Plotted porosity iso-surfaces")
        return fig
    
    def plot_permeability_iso_surfaces(self, volume_data: np.ndarray,
                                     x_coords: np.ndarray,
                                     y_coords: np.ndarray,
                                     z_coords: np.ndarray,
                                     permeability_thresholds: List[float] = None,
                                     log_scale: bool = True,
                                     colorscale: str = 'Hot') -> go.Figure:
        """
        Plot permeability iso-surfaces for reservoir characterization.
        
        Args:
            volume_data: 3D permeability array (z, y, x)
            x_coords: X coordinate array
            y_coords: Y coordinate array
            z_coords: Z coordinate array
            permeability_thresholds: List of permeability thresholds
            log_scale: Whether to use log scale for thresholds
            colorscale: Plotly colorscale
            
        Returns:
            Plotly Figure object
        """
        if permeability_thresholds is None:
            if log_scale:
                permeability_thresholds = [1, 10, 100, 1000]  # mD
            else:
                permeability_thresholds = [0.01, 0.1, 1, 10]
        
        if log_scale:
            # Convert to log scale for visualization
            volume_plot = np.log10(volume_data + 1e-10)
            thresholds_plot = np.log10(np.array(permeability_thresholds))
        else:
            volume_plot = volume_data
            thresholds_plot = permeability_thresholds
        
        fig = self.plot_iso_surface(
            volume_plot, thresholds_plot,
            x_coords, y_coords, z_coords,
            colorscale=colorscale, opacity=0.5
        )
        
        fig.update_layout(title='Permeability Iso-Surfaces')
        
        self.logger.info("Plotted permeability iso-surfaces")
        return fig
    
    def plot_saturation_iso_surfaces(self, volume_data: np.ndarray,
                                    x_coords: np.ndarray,
                                    y_coords: np.ndarray,
                                    z_coords: np.ndarray,
                                    saturation_thresholds: List[float] = None,
                                    colorscale: str = 'RdYlBu') -> go.Figure:
        """
        Plot fluid saturation iso-surfaces.
        
        Args:
            volume_data: 3D saturation array (z, y, x)
            x_coords: X coordinate array
            y_coords: Y coordinate array
            z_coords: Z coordinate array
            saturation_thresholds: List of saturation thresholds
            colorscale: Plotly colorscale
            
        Returns:
            Plotly Figure object
        """
        if saturation_thresholds is None:
            saturation_thresholds = [0.2, 0.4, 0.6, 0.8]
        
        fig = self.plot_iso_surface(
            volume_data, saturation_thresholds,
            x_coords, y_coords, z_coords,
            colorscale=colorscale, opacity=0.5
        )
        
        fig.update_layout(title='Fluid Saturation Iso-Surfaces')
        
        self.logger.info("Plotted saturation iso-surfaces")
        return fig
    
    def create_combined_property_surfaces(self, porosity: np.ndarray,
                                        permeability: np.ndarray,
                                        saturation: np.ndarray,
                                        x_coords: np.ndarray,
                                        y_coords: np.ndarray,
                                        z_coords: np.ndarray) -> go.Figure:
        """
        Create combined visualization of multiple property iso-surfaces.
        
        Args:
            porosity: 3D porosity array
            permeability: 3D permeability array
            saturation: 3D saturation array
            x_coords: X coordinate array
            y_coords: Y coordinate array
            z_coords: Z coordinate array
            
        Returns:
            Plotly Figure object
        """
        fig = make_subplots(
            rows=1, cols=3,
            specs=[[{'type': 'volume'} for _ in range(3)]],
            subplot_titles=['Porosity', 'Permeability', 'Saturation'],
            horizontal_spacing=0.05
        )
        
        # Downsample if needed
        max_size = 50
        for i, (name, volume) in enumerate([('porosity', porosity), 
                                            ('permeability', permeability), 
                                            ('saturation', saturation)]):
            volume_plot = volume.copy()
            x_plot = x_coords.copy()
            y_plot = y_coords.copy()
            z_plot = z_coords.copy()
            
            if volume_plot.shape[0] > max_size:
                skip = volume_plot.shape[0] // max_size
                volume_plot = volume_plot[::skip, :, :]
                z_plot = z_plot[::skip]
            
            if volume_plot.shape[1] > max_size:
                skip = volume_plot.shape[1] // max_size
                volume_plot = volume_plot[:, ::skip, :]
                y_plot = y_plot[::skip]
            
            if volume_plot.shape[2] > max_size:
                skip = volume_plot.shape[2] // max_size
                volume_plot = volume_plot[:, :, ::skip]
                x_plot = x_plot[::skip]
            
            # Create meshgrid
            xx, yy, zz = np.meshgrid(x_plot, y_plot, z_plot, indexing='ij')
            
            # Select appropriate iso-values and colorscale
            if name == 'porosity':
                iso_values = [0.1, 0.2, 0.3]
                colorscale = 'Jet'
            elif name == 'permeability':
                volume_plot = np.log10(volume_plot + 1e-10)
                iso_values = [0, 1, 2]  # log10(mD)
                colorscale = 'Hot'
            else:  # saturation
                iso_values = [0.3, 0.5, 0.7]
                colorscale = 'RdYlBu'
            
            fig.add_trace(go.Volume(
                x=xx,
                y=yy,
                z=zz,
                value=volume_plot,
                isomin=iso_values[0],
                isomax=iso_values[-1],
                opacity=0.3,
                surface_count=3,
                colorscale=colorscale,
                showscale=(i == 0)
            ), row=1, col=i+1)
        
        fig.update_layout(
            title='Combined Property Iso-Surfaces',
            height=800
        )
        
        self.logger.info("Created combined property iso-surfaces")
        return fig
    
    def animate_iso_surface_evolution(self, volume_sequence: List[np.ndarray],
                                     x_coords: np.ndarray,
                                     y_coords: np.ndarray,
                                     z_coords: np.ndarray,
                                     iso_value: float,
                                     colorscale: str = 'Viridis') -> go.Figure:
        """
        Create animation of iso-surface evolution over time.
        
        Args:
            volume_sequence: List of 3D arrays at different time steps
            x_coords: X coordinate array
            y_coords: Y coordinate array
            z_coords: Z coordinate array
            iso_value: Iso-surface value
            colorscale: Plotly colorscale
            
        Returns:
            Plotly Figure object with animation
        """
        frames = []
        
        for i, volume in enumerate(volume_sequence):
            # Downsample if needed
            max_size = 50
            volume_plot = volume.copy()
            x_plot = x_coords.copy()
            y_plot = y_coords.copy()
            z_plot = z_coords.copy()
            
            if volume_plot.shape[0] > max_size:
                skip = volume_plot.shape[0] // max_size
                volume_plot = volume_plot[::skip, :, :]
                z_plot = z_plot[::skip]
            
            if volume_plot.shape[1] > max_size:
                skip = volume_plot.shape[1] // max_size
                volume_plot = volume_plot[:, ::skip, :]
                y_plot = y_plot[::skip]
            
            if volume_plot.shape[2] > max_size:
                skip = volume_plot.shape[2] // max_size
                volume_plot = volume_plot[:, :, ::skip]
                x_plot = x_plot[::skip]
            
            # Create meshgrid
            xx, yy, zz = np.meshgrid(x_plot, y_plot, z_plot, indexing='ij')
            
            frame = go.Frame(
                data=[go.Isosurface(
                    x=xx,
                    y=yy,
                    z=zz,
                    value=volume_plot,
                    isomin=iso_value,
                    isomax=iso_value,
                    opacity=0.6,
                    surface_count=1,
                    colorscale=colorscale,
                    showscale=(i == 0)
                )],
                name=f'Time Step {i}'
            )
            frames.append(frame)
        
        # Create initial frame
        fig = go.Figure(data=frames[0].data)
        
        fig.update_layout(
            title='Iso-Surface Evolution',
            scene=dict(
                xaxis=dict(title='X (m)'),
                yaxis=dict(title='Y (m)'),
                zaxis=dict(title='Z (m)'),
                aspectmode='data'
            ),
            height=800,
            updatemenus=[dict(
                type='buttons',
                buttons=[dict(label='Play',
                           method='animate',
                           args=[None, {'frame': {'duration': 500, 'redraw': True},
                                        'fromcurrent': True}]),
                         dict(label='Pause',
                           method='animate',
                           args=[[None], {'frame': {'duration': 0, 'redraw': False},
                                        'mode': 'immediate'}])]
            )]
        )
        
        fig.frames = frames
        
        self.logger.info(f"Created iso-surface animation with {len(frames)} frames")
        return fig
    
    def export_iso_surface(self, fig: go.Figure,
                          output_path: str,
                          width: int = 1200,
                          height: int = 800) -> None:
        """
        Export iso-surface plot to image file.
        
        Args:
            fig: Plotly Figure object
            output_path: Output image file path
            width: Image width
            height: Image height
        """
        fig.write_image(output_path, width=width, height=height)
        self.logger.info(f"Exported iso-surface to {output_path}")
