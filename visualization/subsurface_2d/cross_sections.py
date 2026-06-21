"""
2D cross-section visualization for subsurface data.
Handles generation and visualization of vertical and horizontal cross-sections.
"""

import numpy as np
import pandas as pd
import xarray as xr
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Tuple, Union
from scipy.interpolate import griddata, interp1d

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.logging import SciMLLogger


class CrossSectionGenerator:
    """Generate cross-sections from 3D subsurface data."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize cross-section generator.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("cross_section_generator")
    
    def vertical_cross_section(self, data_3d: np.ndarray,
                             x_coords: np.ndarray,
                             y_coords: np.ndarray,
                             z_coords: np.ndarray,
                             start_point: Tuple[float, float],
                             end_point: Tuple[float, float],
                             num_points: int = 100) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate vertical cross-section between two points.
        
        Args:
            data_3d: 3D data array (z, y, x)
            x_coords: X coordinate array
            y_coords: Y coordinate array
            z_coords: Z coordinate array
            start_point: (x, y) start point
            end_point: (x, y) end point
            num_points: Number of points along cross-section
            
        Returns:
            Tuple of (cross_section_data, distance_array, z_array)
        """
        # Create line between points
        line_x = np.linspace(start_point[0], end_point[0], num_points)
        line_y = np.linspace(start_point[1], end_point[1], num_points)
        
        # Calculate distance along line
        distances = np.sqrt((line_x - start_point[0])**2 + (line_y - start_point[1])**2)
        
        # Interpolate data along line
        cross_section = np.zeros((len(z_coords), num_points))
        
        for i, z in enumerate(z_coords):
            # Extract 2D slice at this depth
            slice_2d = data_3d[i, :, :]
            
            # Interpolate along line
            points = np.column_stack([x_coords.ravel(), y_coords.ravel()])
            values = slice_2d.ravel()
            
            line_points = np.column_stack([line_x, line_y])
            
            # Remove NaN values
            mask = ~np.isnan(values)
            points_valid = points[mask]
            values_valid = values[mask]
            
            if len(points_valid) > 0:
                cross_section[i, :] = griddata(points_valid, values_valid, line_points, method='linear')
            else:
                cross_section[i, :] = np.nan
        
        self.logger.info(f"Generated vertical cross-section: {cross_section.shape}")
        return cross_section, distances, z_coords
    
    def horizontal_cross_section(self, data_3d: np.ndarray,
                                x_coords: np.ndarray,
                                y_coords: np.ndarray,
                                z_coords: np.ndarray,
                                depth: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate horizontal cross-section at specified depth.
        
        Args:
            data_3d: 3D data array (z, y, x)
            x_coords: X coordinate array
            y_coords: Y coordinate array
            z_coords: Z coordinate array
            depth: Depth value
            
        Returns:
            Tuple of (cross_section_data, x_coords, y_coords)
        """
        # Find closest depth index
        depth_idx = np.argmin(np.abs(z_coords - depth))
        
        # Extract slice
        cross_section = data_3d[depth_idx, :, :]
        
        self.logger.info(f"Generated horizontal cross-section at depth {depth} (index {depth_idx})")
        return cross_section, x_coords, y_coords
    
    def arbitrary_cross_section(self, data_3d: np.ndarray,
                              x_coords: np.ndarray,
                              y_coords: np.ndarray,
                              z_coords: np.ndarray,
                              line_points: List[Tuple[float, float, float]]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generate arbitrary 3D cross-section along a 3D line.
        
        Args:
            data_3d: 3D data array (z, y, x)
            x_coords: X coordinate array
            y_coords: Y coordinate array
            z_coords: Z coordinate array
            line_points: List of (x, y, z) points defining the line
            
        Returns:
            Tuple of (cross_section_data, distance_array, perpendicular_coords)
        """
        # Interpolate along 3D line
        num_points = len(line_points)
        cross_section = np.zeros(num_points)
        distances = np.zeros(num_points)
        
        for i, (x, y, z) in enumerate(line_points):
            # Calculate distance from start
            if i > 0:
                dx = x - line_points[i-1][0]
                dy = y - line_points[i-1][1]
                dz = z - line_points[i-1][2]
                distances[i] = distances[i-1] + np.sqrt(dx**2 + dy**2 + dz**2)
            
            # Find nearest grid point
            x_idx = np.argmin(np.abs(x_coords - x))
            y_idx = np.argmin(np.abs(y_coords - y))
            z_idx = np.argmin(np.abs(z_coords - z))
            
            # Extract value
            cross_section[i] = data_3d[z_idx, y_idx, x_idx]
        
        self.logger.info(f"Generated arbitrary cross-section: {len(cross_section)} points")
        return cross_section, distances, np.arange(num_points)
    
    def create_fence_diagram(self, data_3d: np.ndarray,
                            x_coords: np.ndarray,
                            y_coords: np.ndarray,
                            z_coords: np.ndarray,
                            fence_lines: List[List[Tuple[float, float]]]) -> go.Figure:
        """
        Create fence diagram with multiple cross-sections.
        
        Args:
            data_3d: 3D data array (z, y, x)
            x_coords: X coordinate array
            y_coords: Y coordinate array
            z_coords: Z coordinate array
            fence_lines: List of line segments, each a list of (x, y) points
            
        Returns:
            Plotly Figure object
        """
        fig = make_subplots(
            rows=1, cols=len(fence_lines),
            subplot_titles=[f'Line {i+1}' for i in range(len(fence_lines))],
            shared_yaxes=True
        )
        
        for i, line_points in enumerate(fence_lines):
            if len(line_points) < 2:
                continue
            
            # Generate cross-section
            cross_section, distances, z_array = self.vertical_cross_section(
                data_3d, x_coords, y_coords, z_coords,
                line_points[0], line_points[-1]
            )
            
            # Add heatmap
            fig.add_trace(
                go.Heatmap(
                    z=cross_section,
                    x=distances,
                    y=z_array,
                    colorscale='Viridis',
                    showscale=(i == 0)
                ),
                row=1, col=i+1
            )
        
        fig.update_layout(
            title='Fence Diagram',
            height=600,
            xaxis_title='Distance (m)',
            yaxis_title='Depth (m)'
        )
        
        self.logger.info(f"Created fence diagram with {len(fence_lines)} lines")
        return fig


class CrossSectionVisualizer:
    """Visualize cross-section data."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize cross-section visualizer.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("cross_section_visualizer")
        self.generator = CrossSectionGenerator(logger)
    
    def plot_vertical_section(self, cross_section: np.ndarray,
                            distances: np.ndarray,
                            z_coords: np.ndarray,
                            title: str = 'Vertical Cross-Section',
                            colorscale: str = 'Viridis') -> go.Figure:
        """
        Plot vertical cross-section.
        
        Args:
            cross_section: 2D cross-section data (depth, distance)
            distances: Distance array
            z_coords: Depth coordinate array
            title: Plot title
            colorscale: Plotly colorscale
            
        Returns:
            Plotly Figure object
        """
        fig = go.Figure()
        
        fig.add_trace(go.Heatmap(
            z=cross_section,
            x=distances,
            y=z_coords,
            colorscale=colorscale,
            colorbar=dict(title='Value')
        ))
        
        fig.update_layout(
            title=title,
            xaxis=dict(title='Distance (m)'),
            yaxis=dict(title='Depth (m)', autorange='reversed'),
            height=600
        )
        
        self.logger.info("Created vertical cross-section plot")
        return fig
    
    def plot_horizontal_section(self, cross_section: np.ndarray,
                               x_coords: np.ndarray,
                               y_coords: np.ndarray,
                               depth: float,
                               title: str = 'Horizontal Cross-Section',
                               colorscale: str = 'Viridis') -> go.Figure:
        """
        Plot horizontal cross-section.
        
        Args:
            cross_section: 2D cross-section data (y, x)
            x_coords: X coordinate array
            y_coords: Y coordinate array
            depth: Depth value
            title: Plot title
            colorscale: Plotly colorscale
            
        Returns:
            Plotly Figure object
        """
        fig = go.Figure()
        
        fig.add_trace(go.Heatmap(
            z=cross_section,
            x=x_coords,
            y=y_coords,
            colorscale=colorscale,
            colorbar=dict(title='Value')
        ))
        
        fig.update_layout(
            title=f'{title} at {depth:.1f} m depth',
            xaxis=dict(title='X (m)'),
            yaxis=dict(title='Y (m)'),
            height=600
        )
        
        self.logger.info("Created horizontal cross-section plot")
        return fig
    
    def plot_multiple_sections(self, sections: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
                             section_names: List[str],
                             colorscale: str = 'Viridis') -> go.Figure:
        """
        Plot multiple cross-sections in subplots.
        
        Args:
            sections: List of (data, x_coords, y_coords) tuples
            section_names: List of section names
            colorscale: Plotly colorscale
            
        Returns:
            Plotly Figure object
        """
        num_sections = len(sections)
        fig = make_subplots(
            rows=1, cols=num_sections,
            subplot_titles=section_names,
            shared_yaxes=True
        )
        
        for i, (data, x_coords, y_coords) in enumerate(sections):
            fig.add_trace(
                go.Heatmap(
                    z=data,
                    x=x_coords,
                    y=y_coords,
                    colorscale=colorscale,
                    showscale=(i == 0)
                ),
                row=1, col=i+1
            )
        
        fig.update_layout(
            title='Multiple Cross-Sections',
            height=600
        )
        
        self.logger.info(f"Created plot with {num_sections} sections")
        return fig
    
    def add_well_log_to_section(self, fig: go.Figure,
                               well_data: pd.DataFrame,
                               distance: float,
                               depth_col: str = 'DEPT',
                               curve_col: str = 'GR',
                               color: str = 'red') -> go.Figure:
        """
        Add well log to cross-section plot.
        
        Args:
            fig: Plotly Figure object
            well_data: DataFrame with well log data
            distance: Distance along cross-section for well location
            depth_col: Depth column name
            curve_col: Curve column name
            color: Line color
            
        Returns:
            Updated Figure object
        """
        if depth_col not in well_data.columns or curve_col not in well_data.columns:
            self.logger.warning(f"Required columns not found in well data")
            return fig
        
        fig.add_trace(go.Scatter(
            x=[distance] * len(well_data),
            y=well_data[depth_col],
            mode='lines',
            line=dict(color=color, width=2),
            name=f'Well Log ({curve_col})'
        ))
        
        self.logger.info("Added well log to cross-section")
        return fig
    
    def create_interactive_section(self, data_3d: np.ndarray,
                                  x_coords: np.ndarray,
                                  y_coords: np.ndarray,
                                  z_coords: np.ndarray) -> go.Figure:
        """
        Create interactive cross-section with sliders.
        
        Args:
            data_3d: 3D data array (z, y, x)
            x_coords: X coordinate array
            y_coords: Y coordinate array
            z_coords: Z coordinate array
            
        Returns:
            Plotly Figure object with sliders
        """
        # Create initial horizontal section at mid-depth
        mid_depth_idx = len(z_coords) // 2
        initial_section = data_3d[mid_depth_idx, :, :]
        
        fig = go.Figure()
        
        # Add initial section
        heatmap = go.Heatmap(
            z=initial_section,
            x=x_coords,
            y=y_coords,
            colorscale='Viridis',
            colorbar=dict(title='Value')
        )
        fig.add_trace(heatmap)
        
        # Add slider for depth
        steps = []
        for i, depth in enumerate(z_coords):
            step = dict(
                method='update',
                args=[{'z': [data_3d[i, :, :]]}],
                label=f'{depth:.1f} m'
            )
            steps.append(step)
        
        sliders = [dict(
            active=mid_depth_idx,
            currentvalue={'prefix': 'Depth: '},
            pad={'t': 50},
            steps=steps
        )]
        
        fig.update_layout(
            title='Interactive Cross-Section',
            xaxis=dict(title='X (m)'),
            yaxis=dict(title='Y (m)'),
            height=600,
            sliders=sliders
        )
        
        self.logger.info("Created interactive cross-section with depth slider")
        return fig
    
    def export_section_to_image(self, fig: go.Figure,
                               output_path: str,
                               width: int = 1200,
                               height: int = 800) -> None:
        """
        Export cross-section to image file.
        
        Args:
            fig: Plotly Figure object
            output_path: Output image file path
            width: Image width
            height: Image height
        """
        fig.write_image(output_path, width=width, height=height)
        self.logger.info(f"Exported cross-section to {output_path}")
