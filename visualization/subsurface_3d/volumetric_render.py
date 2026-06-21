"""
3D volumetric rendering for subsurface data.
Handles volumetric visualization of reservoir properties and multi-modal data.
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


class VolumetricRenderer:
    """Render 3D volumetric data for subsurface visualization."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize volumetric renderer.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("volumetric_renderer")
    
    def create_volume_slice(self, volume_data: np.ndarray,
                          x_coords: np.ndarray,
                          y_coords: np.ndarray,
                          z_coords: np.ndarray,
                          axis: str = 'z',
                          slice_index: int = None,
                          colorscale: str = 'Viridis') -> go.Figure:
        """
        Create a slice through 3D volume.
        
        Args:
            volume_data: 3D data array (z, y, x)
            x_coords: X coordinate array
            y_coords: Y coordinate array
            z_coords: Z coordinate array
            axis: Axis to slice along ('x', 'y', or 'z')
            slice_index: Index of slice (None for middle)
            colorscale: Plotly colorscale
            
        Returns:
            Plotly Figure object
        """
        if slice_index is None:
            if axis == 'z':
                slice_index = volume_data.shape[0] // 2
            elif axis == 'y':
                slice_index = volume_data.shape[1] // 2
            elif axis == 'x':
                slice_index = volume_data.shape[2] // 2
        
        # Extract slice
        if axis == 'z':
            slice_data = volume_data[slice_index, :, :]
            x_axis, y_axis = x_coords, y_coords
            title = f'Z-Slice at {z_coords[slice_index]:.1f} m'
        elif axis == 'y':
            slice_data = volume_data[:, slice_index, :]
            x_axis, y_axis = x_coords, z_coords
            title = f'Y-Slice at {y_coords[slice_index]:.1f} m'
        elif axis == 'x':
            slice_data = volume_data[:, :, slice_index]
            x_axis, y_axis = y_coords, z_coords
            title = f'X-Slice at {x_coords[slice_index]:.1f} m'
        else:
            raise ValueError(f"Unknown axis: {axis}")
        
        fig = go.Figure()
        
        fig.add_trace(go.Heatmap(
            z=slice_data,
            x=x_axis,
            y=y_axis,
            colorscale=colorscale,
            colorbar=dict(title='Value')
        ))
        
        fig.update_layout(
            title=title,
            height=600
        )
        
        self.logger.info(f"Created {axis}-slice at index {slice_index}")
        return fig
    
    def create_orthogonal_slices(self, volume_data: np.ndarray,
                                x_coords: np.ndarray,
                                y_coords: np.ndarray,
                                z_coords: np.ndarray,
                                colorscale: str = 'Viridis') -> go.Figure:
        """
        Create three orthogonal slices through volume.
        
        Args:
            volume_data: 3D data array (z, y, x)
            x_coords: X coordinate array
            y_coords: Y coordinate array
            z_coords: Z coordinate array
            colorscale: Plotly colorscale
            
        Returns:
            Plotly Figure object with subplots
        """
        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=['XY Slice', 'XZ Slice', 'YZ Slice'],
            horizontal_spacing=0.05
        )
        
        # XY slice (Z-axis)
        mid_z = volume_data.shape[0] // 2
        fig.add_trace(
            go.Heatmap(
                z=volume_data[mid_z, :, :],
                x=x_coords,
                y=y_coords,
                colorscale=colorscale,
                showscale=False
            ),
            row=1, col=1
        )
        
        # XZ slice (Y-axis)
        mid_y = volume_data.shape[1] // 2
        fig.add_trace(
            go.Heatmap(
                z=volume_data[:, mid_y, :],
                x=x_coords,
                y=z_coords,
                colorscale=colorscale,
                showscale=False
            ),
            row=1, col=2
        )
        
        # YZ slice (X-axis)
        mid_x = volume_data.shape[2] // 2
        fig.add_trace(
            go.Heatmap(
                z=volume_data[:, :, mid_x],
                x=y_coords,
                y=z_coords,
                colorscale=colorscale,
                colorbar=dict(title='Value')
            ),
            row=1, col=3
        )
        
        fig.update_layout(
            title='Orthogonal Volume Slices',
            height=600
        )
        
        self.logger.info("Created orthogonal slices")
        return fig
    
    def create_volume_render(self, volume_data: np.ndarray,
                            x_coords: np.ndarray,
                            y_coords: np.ndarray,
                            z_coords: np.ndarray,
                            isosurface_values: Optional[List[float]] = None,
                            colorscale: str = 'Viridis',
                            opacity: float = 0.3) -> go.Figure:
        """
        Create 3D volume rendering with isosurfaces.
        
        Args:
            volume_data: 3D data array (z, y, x)
            x_coords: X coordinate array
            y_coords: Y coordinate array
            z_coords: Z coordinate array
            isosurface_values: List of isosurface values
            colorscale: Plotly colorscale
            opacity: Surface opacity
            
        Returns:
            Plotly Figure object
        """
        fig = go.Figure()
        
        # Downsample if too large
        max_size = 50
        if volume_data.shape[0] > max_size:
            skip_z = volume_data.shape[0] // max_size
            volume_data = volume_data[::skip_z, :, :]
            z_coords = z_coords[::skip_z]
        
        if volume_data.shape[1] > max_size:
            skip_y = volume_data.shape[1] // max_size
            volume_data = volume_data[:, ::skip_y, :]
            y_coords = y_coords[::skip_y]
        
        if volume_data.shape[2] > max_size:
            skip_x = volume_data.shape[2] // max_size
            volume_data = volume_data[:, :, ::skip_x]
            x_coords = x_coords[::skip_x]
        
        # Create meshgrid for coordinates
        xx, yy, zz = np.meshgrid(x_coords, y_coords, z_coords, indexing='ij')
        
        # Add isosurfaces
        if isosurface_values is None:
            # Use percentiles
            isosurface_values = [
                np.percentile(volume_data, 25),
                np.percentile(volume_data, 50),
                np.percentile(volume_data, 75)
            ]
        
        for i, value in enumerate(isosurface_values):
            fig.add_trace(go.Isosurface(
                x=xx,
                y=yy,
                z=zz,
                value=volume_data,
                isomin=value,
                isomax=value,
                opacity=opacity,
                surface_count=1,
                colorscale=colorscale,
                showscale=(i == 0),
                colorbar=dict(title='Value') if i == 0 else None,
                name=f'Isosurface {value:.2f}'
            ))
        
        fig.update_layout(
            title='3D Volume Rendering',
            scene=dict(
                xaxis=dict(title='X (m)'),
                yaxis=dict(title='Y (m)'),
                zaxis=dict(title='Z (m)'),
                aspectmode='data'
            ),
            height=800
        )
        
        self.logger.info(f"Created volume render with {len(isosurface_values)} isosurfaces")
        return fig
    
    def create_scatter_volume(self, volume_data: np.ndarray,
                            x_coords: np.ndarray,
                            y_coords: np.ndarray,
                            z_coords: np.ndarray,
                            threshold: Optional[float] = None,
                            sample_rate: float = 0.1) -> go.Figure:
        """
        Create 3D scatter plot of volume data.
        
        Args:
            volume_data: 3D data array (z, y, x)
            x_coords: X coordinate array
            y_coords: Y coordinate array
            z_coords: Z coordinate array
            threshold: Value threshold for inclusion
            sample_rate: Sampling rate (0-1)
            
        Returns:
            Plotly Figure object
        """
        # Create coordinate arrays
        xx, yy, zz = np.meshgrid(x_coords, y_coords, z_coords, indexing='ij')
        
        # Flatten arrays
        x_flat = xx.flatten()
        y_flat = yy.flatten()
        z_flat = zz.flatten()
        values_flat = volume_data.flatten()
        
        # Apply threshold if specified
        if threshold is not None:
            mask = values_flat >= threshold
            x_flat = x_flat[mask]
            y_flat = y_flat[mask]
            z_flat = z_flat[mask]
            values_flat = values_flat[mask]
        
        # Sample points
        if sample_rate < 1.0:
            n_samples = int(len(x_flat) * sample_rate)
            indices = np.random.choice(len(x_flat), n_samples, replace=False)
            x_flat = x_flat[indices]
            y_flat = y_flat[indices]
            z_flat = z_flat[indices]
            values_flat = values_flat[indices]
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter3d(
            x=x_flat,
            y=y_flat,
            z=z_flat,
            mode='markers',
            marker=dict(
                size=2,
                color=values_flat,
                colorscale='Viridis',
                opacity=0.6
            ),
            text=values_flat,
            hovertemplate='X: %{x:.1f}<br>Y: %{y:.1f}<br>Z: %{z:.1f}<br>Value: %{text:.2f}<extra></extra>'
        ))
        
        fig.update_layout(
            title='3D Scatter Volume',
            scene=dict(
                xaxis=dict(title='X (m)'),
                yaxis=dict(title='Y (m)'),
                zaxis=dict(title='Z (m)'),
                aspectmode='data'
            ),
            height=800
        )
        
        self.logger.info(f"Created scatter volume with {len(x_flat)} points")
        return fig
    
    def create_multi_volume_comparison(self, volumes: Dict[str, np.ndarray],
                                     x_coords: np.ndarray,
                                     y_coords: np.ndarray,
                                     z_coords: np.ndarray,
                                     colorscale: str = 'Viridis') -> go.Figure:
        """
        Compare multiple volumes side by side.
        
        Args:
            volumes: Dictionary mapping volume names to 3D arrays
            x_coords: X coordinate array
            y_coords: Y coordinate array
            z_coords: Z coordinate array
            colorscale: Plotly colorscale
            
        Returns:
            Plotly Figure object
        """
        num_volumes = len(volumes)
        fig = make_subplots(
            rows=1, cols=num_volumes,
            subplot_titles=list(volumes.keys()),
            specs=[[{'type': 'volume'} for _ in range(num_volumes)]],
            horizontal_spacing=0.05
        )
        
        for i, (name, volume) in enumerate(volumes.items()):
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
            
            fig.add_trace(go.Volume(
                x=xx,
                y=yy,
                z=zz,
                value=volume_plot,
                isomin=np.percentile(volume_plot, 25),
                isomax=np.percentile(volume_plot, 75),
                opacity=0.3,
                surface_count=2,
                colorscale=colorscale,
                showscale=(i == 0)
            ), row=1, col=i+1)
        
        fig.update_layout(
            title='Multi-Volume Comparison',
            height=800
        )
        
        self.logger.info(f"Compared {num_volumes} volumes")
        return fig
    
    def export_volume_render(self, fig: go.Figure,
                           output_path: str,
                           width: int = 1200,
                           height: int = 800) -> None:
        """
        Export volume render to image file.
        
        Args:
            fig: Plotly Figure object
            output_path: Output image file path
            width: Image width
            height: Image height
        """
        fig.write_image(output_path, width=width, height=height)
        self.logger.info(f"Exported volume render to {output_path}")
