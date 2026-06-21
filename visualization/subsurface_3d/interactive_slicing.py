"""
Interactive slicing module for 3D subsurface data.
Handles interactive slicing and exploration of 3D volumes.
"""

import numpy as np
import pandas as pd
import xarray as xr
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Tuple, Union

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.logging import SciMLLogger


class InteractiveSlicer:
    """Interactive slicing and exploration of 3D volumes."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize interactive slicer.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("interactive_slicer")
    
    def create_interactive_slice_viewer(self, volume_data: np.ndarray,
                                      x_coords: np.ndarray,
                                      y_coords: np.ndarray,
                                      z_coords: np.ndarray,
                                      colorscale: str = 'Viridis') -> go.Figure:
        """
        Create interactive slice viewer with sliders.
        
        Args:
            volume_data: 3D data array (z, y, x)
            x_coords: X coordinate array
            y_coords: Y coordinate array
            z_coords: Z coordinate array
            colorscale: Plotly colorscale
            
        Returns:
            Plotly Figure object with sliders
        """
        # Create initial slice at mid-points
        mid_z = volume_data.shape[0] // 2
        mid_y = volume_data.shape[1] // 2
        mid_x = volume_data.shape[2] // 2
        
        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=['XY Slice', 'XZ Slice', 'YZ Slice'],
            horizontal_spacing=0.05
        )
        
        # Initial slices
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
        
        # Create sliders
        z_steps = []
        for i in range(volume_data.shape[0]):
            z_steps.append(dict(
                method='update',
                args=[{'z': [volume_data[i, :, :], None, None]}],
                label=f'{z_coords[i]:.1f} m'
            ))
        
        y_steps = []
        for i in range(volume_data.shape[1]):
            y_steps.append(dict(
                method='update',
                args=[{'z': [None, volume_data[:, i, :], None]}],
                label=f'{y_coords[i]:.1f} m'
            ))
        
        x_steps = []
        for i in range(volume_data.shape[2]):
            x_steps.append(dict(
                method='update',
                args=[{'z': [None, None, volume_data[:, :, i]]}],
                label=f'{x_coords[i]:.1f} m'
            ))
        
        fig.update_layout(
            title='Interactive Slice Viewer',
            height=600,
            sliders=[
                dict(
                    active=mid_z,
                    currentvalue={'prefix': 'Z: '},
                    pad={'t': 50},
                    steps=z_steps,
                    len=0.3
                ),
                dict(
                    active=mid_y,
                    currentvalue={'prefix': 'Y: '},
                    pad={'t': 100},
                    steps=y_steps,
                    len=0.3
                ),
                dict(
                    active=mid_x,
                    currentvalue={'prefix': 'X: '},
                    pad={'t': 150},
                    steps=x_steps,
                    len=0.3
                )
            ]
        )
        
        self.logger.info("Created interactive slice viewer with 3 sliders")
        return fig
    
    def create_arbitrary_slice_tool(self, volume_data: np.ndarray,
                                   x_coords: np.ndarray,
                                   y_coords: np.ndarray,
                                   z_coords: np.ndarray,
                                   colorscale: str = 'Viridis') -> go.Figure:
        """
        Create tool for arbitrary slicing through volume.
        
        Args:
            volume_data: 3D data array (z, y, x)
            x_coords: X coordinate array
            y_coords: Y coordinate array
            z_coords: Z coordinate array
            colorscale: Plotly colorscale
            
        Returns:
            Plotly Figure object
        """
        # Create initial diagonal slice
        num_points = min(volume_data.shape)
        diagonal_slice = np.zeros(num_points)
        
        for i in range(num_points):
            idx = min(i, volume_data.shape[0]-1)
            idy = min(i, volume_data.shape[1]-1)
            idx_x = min(i, volume_data.shape[2]-1)
            diagonal_slice[i] = volume_data[idx, idy, idx_x]
        
        fig = go.Figure()
        
        fig.add_trace(go.Heatmap(
            z=diagonal_slice.reshape(1, -1),
            x=np.arange(num_points),
            y=[0],
            colorscale=colorscale,
            colorbar=dict(title='Value')
        ))
        
        fig.update_layout(
            title='Arbitrary Slice (Diagonal)',
            xaxis=dict(title='Position along diagonal'),
            yaxis=dict(showticklabels=False),
            height=400
        )
        
        self.logger.info("Created arbitrary slice tool")
        return fig
    
    def create_multi_planar_view(self, volume_data: np.ndarray,
                                 x_coords: np.ndarray,
                                 y_coords: np.ndarray,
                                 z_coords: np.ndarray,
                                 slice_indices: Optional[Tuple[int, int, int]] = None,
                                 colorscale: str = 'Viridis') -> go.Figure:
        """
        Create multi-planar view with three orthogonal slices.
        
        Args:
            volume_data: 3D data array (z, y, x)
            x_coords: X coordinate array
            y_coords: Y coordinate array
            z_coords: Z coordinate array
            slice_indices: Tuple of (z_idx, y_idx, x_idx) for slices
            colorscale: Plotly colorscale
            
        Returns:
            Plotly Figure object
        """
        if slice_indices is None:
            slice_indices = (
                volume_data.shape[0] // 2,
                volume_data.shape[1] // 2,
                volume_data.shape[2] // 2
            )
        
        z_idx, y_idx, x_idx = slice_indices
        
        fig = make_subplots(
            rows=1, cols=3,
            subplot_titles=[
                f'XY Slice (Z={z_coords[z_idx]:.1f} m)',
                f'XZ Slice (Y={y_coords[y_idx]:.1f} m)',
                f'YZ Slice (X={x_coords[x_idx]:.1f} m)'
            ],
            horizontal_spacing=0.05
        )
        
        fig.add_trace(
            go.Heatmap(
                z=volume_data[z_idx, :, :],
                x=x_coords,
                y=y_coords,
                colorscale=colorscale,
                showscale=False
            ),
            row=1, col=1
        )
        
        fig.add_trace(
            go.Heatmap(
                z=volume_data[:, y_idx, :],
                x=x_coords,
                y=z_coords,
                colorscale=colorscale,
                showscale=False
            ),
            row=1, col=2
        )
        
        fig.add_trace(
            go.Heatmap(
                z=volume_data[:, :, x_idx],
                x=y_coords,
                y=z_coords,
                colorscale=colorscale,
                colorbar=dict(title='Value')
            ),
            row=1, col=3
        )
        
        fig.update_layout(
            title='Multi-Planar View',
            height=600
        )
        
        self.logger.info("Created multi-planar view")
        return fig
    
    def create_oblique_slice(self, volume_data: np.ndarray,
                             x_coords: np.ndarray,
                             y_coords: np.ndarray,
                             z_coords: np.ndarray,
                             normal_vector: Tuple[float, float, float],
                             point: Tuple[float, float, float],
                             colorscale: str = 'Viridis') -> go.Figure:
        """
        Create oblique slice through volume.
        
        Args:
            volume_data: 3D data array (z, y, x)
            x_coords: X coordinate array
            y_coords: Y coordinate array
            z_coords: Z coordinate array
            normal_vector: Normal vector of slice plane
            point: Point on slice plane
            colorscale: Plotly colorscale
            
        Returns:
            Plotly Figure object
        """
        # Simplified oblique slice (would need more sophisticated interpolation)
        # For now, create a diagonal slice
        
        num_points = min(volume_data.shape)
        slice_data = np.zeros(num_points)
        
        for i in range(num_points):
            idx = min(i, volume_data.shape[0]-1)
            idy = min(i, volume_data.shape[1]-1)
            idx_x = min(i, volume_data.shape[2]-1)
            slice_data[i] = volume_data[idx, idy, idx_x]
        
        fig = go.Figure()
        
        fig.add_trace(go.Heatmap(
            z=slice_data.reshape(1, -1),
            x=np.arange(num_points),
            y=[0],
            colorscale=colorscale,
            colorbar=dict(title='Value')
        ))
        
        fig.update_layout(
            title=f'Oblique Slice (Normal: {normal_vector})',
            xaxis=dict(title='Position'),
            yaxis=dict(showticklabels=False),
            height=400
        )
        
        self.logger.info("Created oblique slice")
        return fig
    
    def create_slice_animation(self, volume_data: np.ndarray,
                              x_coords: np.ndarray,
                              y_coords: np.ndarray,
                              z_coords: np.ndarray,
                              axis: str = 'z',
                              colorscale: str = 'Viridis') -> go.Figure:
        """
        Create animation of slices along an axis.
        
        Args:
            volume_data: 3D data array (z, y, x)
            x_coords: X coordinate array
            y_coords: Y coordinate array
            z_coords: Z coordinate array
            axis: Axis to animate along ('x', 'y', or 'z')
            colorscale: Plotly colorscale
            
        Returns:
            Plotly Figure object with animation
        """
        frames = []
        
        if axis == 'z':
            for i in range(volume_data.shape[0]):
                frame = go.Frame(
                    data=[go.Heatmap(
                        z=volume_data[i, :, :],
                        x=x_coords,
                        y=y_coords,
                        colorscale=colorscale,
                        showscale=(i == 0)
                    )],
                    name=f'Z={z_coords[i]:.1f} m'
                )
                frames.append(frame)
            
            initial_data = frames[0].data
            title = 'Z-Slice Animation'
            
        elif axis == 'y':
            for i in range(volume_data.shape[1]):
                frame = go.Frame(
                    data=[go.Heatmap(
                        z=volume_data[:, i, :],
                        x=x_coords,
                        y=z_coords,
                        colorscale=colorscale,
                        showscale=(i == 0)
                    )],
                    name=f'Y={y_coords[i]:.1f} m'
                )
                frames.append(frame)
            
            initial_data = frames[0].data
            title = 'Y-Slice Animation'
            
        elif axis == 'x':
            for i in range(volume_data.shape[2]):
                frame = go.Frame(
                    data=[go.Heatmap(
                        z=volume_data[:, :, i],
                        x=y_coords,
                        y=z_coords,
                        colorscale=colorscale,
                        showscale=(i == 0)
                    )],
                    name=f'X={x_coords[i]:.1f} m'
                )
                frames.append(frame)
            
            initial_data = frames[0].data
            title = 'X-Slice Animation'
        
        else:
            raise ValueError(f"Unknown axis: {axis}")
        
        fig = go.Figure(data=initial_data)
        
        fig.update_layout(
            title=title,
            height=600,
            updatemenus=[dict(
                type='buttons',
                buttons=[dict(label='Play',
                           method='animate',
                           args=[None, {'frame': {'duration': 200, 'redraw': True},
                                        'fromcurrent': True}]),
                         dict(label='Pause',
                           method='animate',
                           args=[[None], {'frame': {'duration': 0, 'redraw': False},
                                        'mode': 'immediate'}])]
            )]
        )
        
        fig.frames = frames
        
        self.logger.info(f"Created {axis}-slice animation with {len(frames)} frames")
        return fig
    
    def add_well_path_to_slice(self, fig: go.Figure,
                               well_path: pd.DataFrame,
                               x_col: str = 'x',
                               y_col: str = 'y',
                               z_col: str = 'z',
                               color: str = 'red') -> go.Figure:
        """
        Add well path to slice view.
        
        Args:
            fig: Plotly Figure object
            well_path: DataFrame with well path coordinates
            x_col: X coordinate column name
            y_col: Y coordinate column name
            z_col: Z coordinate column name
            color: Line color
            
        Returns:
            Updated Figure object
        """
        fig.add_trace(go.Scatter3d(
            x=well_path[x_col],
            y=well_path[y_col],
            z=well_path[z_col],
            mode='lines',
            line=dict(color=color, width=3),
            name='Well Path'
        ))
        
        self.logger.info("Added well path to slice view")
        return fig
    
    def export_slice_animation(self, fig: go.Figure,
                             output_path: str,
                             format: str = 'gif') -> None:
        """
        Export slice animation to file.
        
        Args:
            fig: Plotly Figure object
            output_path: Output file path
            format: Output format ('gif', 'mp4')
        """
        if format == 'gif':
            fig.write_animation(output_path, format='gif')
        elif format == 'mp4':
            fig.write_animation(output_path, format='mp4')
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        self.logger.info(f"Exported slice animation to {output_path}")
