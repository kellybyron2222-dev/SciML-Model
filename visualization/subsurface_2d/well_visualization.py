"""
Well log visualization for 2D subsurface view.
Handles well log plotting, track visualization, and multi-well comparison.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Tuple, Union
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.logging import SciMLLogger


class WellLogVisualizer:
    """Visualize well log data in 2D track format."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize well log visualizer.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("well_log_visualizer")
    
    def plot_single_curve(self, df: pd.DataFrame,
                         depth_col: str = 'DEPT',
                         curve_col: str = 'GR',
                         title: str = 'Well Log Curve',
                         color: str = 'blue',
                         log_scale: bool = False) -> go.Figure:
        """
        Plot a single well log curve.
        
        Args:
            df: DataFrame with well log data
            depth_col: Depth column name
            curve_col: Curve column name
            title: Plot title
            color: Line color
            log_scale: Whether to use logarithmic scale
            
        Returns:
            Plotly Figure object
        """
        if depth_col not in df.columns or curve_col not in df.columns:
            self.logger.warning(f"Required columns not found: {depth_col}, {curve_col}")
            return go.Figure()
        
        fig = go.Figure()
        
        fig.add_trace(go.Scatter(
            x=df[curve_col],
            y=df[depth_col],
            mode='lines',
            line=dict(color=color, width=1),
            name=curve_col
        ))
        
        fig.update_layout(
            title=title,
            xaxis=dict(title=curve_col, type='log' if log_scale else 'linear'),
            yaxis=dict(title='Depth (m)', autorange='reversed'),
            height=800
        )
        
        self.logger.info(f"Plotted single curve: {curve_col}")
        return fig
    
    def plot_multiple_curves(self, df: pd.DataFrame,
                           depth_col: str = 'DEPT',
                           curve_cols: List[str] = None,
                           colorscale: str = 'Viridis') -> go.Figure:
        """
        Plot multiple well log curves in separate tracks.
        
        Args:
            df: DataFrame with well log data
            depth_col: Depth column name
            curve_cols: List of curve column names
            colorscale: Plotly colorscale
            
        Returns:
            Plotly Figure object
        """
        if curve_cols is None:
            curve_cols = ['GR', 'RHOB', 'NPHI', 'DT', 'RES']
        
        # Filter to available curves
        available_curves = [c for c in curve_cols if c in df.columns]
        
        if len(available_curves) == 0:
            self.logger.warning("No available curves to plot")
            return go.Figure()
        
        fig = make_subplots(
            rows=1, cols=len(available_curves),
            shared_yaxes=True,
            subplot_titles=available_curves,
            horizontal_spacing=0.02
        )
        
        for i, curve in enumerate(available_curves):
            fig.add_trace(
                go.Scatter(
                    x=df[curve],
                    y=df[depth_col],
                    mode='lines',
                    line=dict(width=1),
                    name=curve,
                    showlegend=False
                ),
                row=1, col=i+1
            )
        
        fig.update_layout(
            title='Well Log Tracks',
            height=800,
            yaxis=dict(title='Depth (m)', autorange='reversed')
        )
        
        self.logger.info(f"Plotted {len(available_curves)} curves")
        return fig
    
    def plot_track_format(self, df: pd.DataFrame,
                         depth_col: str = 'DEPT',
                         track_config: List[Dict] = None) -> go.Figure:
        """
        Plot well logs in standard track format.
        
        Args:
            df: DataFrame with well log data
            depth_col: Depth column name
            track_config: List of track configuration dictionaries
                          Each dict should have 'curves', 'scale', 'title'
            
        Returns:
            Plotly Figure object
        """
        if track_config is None:
            track_config = [
                {
                    'curves': ['GR', 'CAL'],
                    'scale': 'linear',
                    'title': 'Gamma Ray & Caliper'
                },
                {
                    'curves': ['RHOB', 'NPHI'],
                    'scale': 'linear',
                    'title': 'Density & Neutron'
                },
                {
                    'curves': ['DT'],
                    'scale': 'linear',
                    'title': 'Sonic'
                },
                {
                    'curves': ['RES'],
                    'scale': 'log',
                    'title': 'Resistivity'
                }
            ]
        
        fig = make_subplots(
            rows=1, cols=len(track_config),
            shared_yaxes=True,
            subplot_titles=[t['title'] for t in track_config],
            horizontal_spacing=0.02
        )
        
        for i, track in enumerate(track_config):
            curves = [c for c in track['curves'] if c in df.columns]
            
            for curve in curves:
                fig.add_trace(
                    go.Scatter(
                        x=df[curve],
                        y=df[depth_col],
                        mode='lines',
                        line=dict(width=1),
                        name=curve,
                        showlegend=False
                    ),
                    row=1, col=i+1
                )
            
            # Set axis scale
            xaxis_type = 'log' if track.get('scale') == 'log' else 'linear'
            fig.update_xaxes(type=xaxis_type, row=1, col=i+1)
        
        fig.update_layout(
            title='Well Log Track Format',
            height=800,
            yaxis=dict(title='Depth (m)', autorange='reversed')
        )
        
        self.logger.info("Plotted well logs in track format")
        return fig
    
    def plot_crossplot(self, df: pd.DataFrame,
                      x_curve: str = 'NPHI',
                      y_curve: str = 'RHOB',
                      depth_col: str = 'DEPT',
                      color_by: Optional[str] = None) -> go.Figure:
        """
        Create crossplot between two curves.
        
        Args:
            df: DataFrame with well log data
            x_curve: X-axis curve name
            y_curve: Y-axis curve name
            depth_col: Depth column name
            color_by: Column to use for coloring points
            
        Returns:
            Plotly Figure object
        """
        if x_curve not in df.columns or y_curve not in df.columns:
            self.logger.warning(f"Required curves not found: {x_curve}, {y_curve}")
            return go.Figure()
        
        fig = go.Figure()
        
        scatter = go.Scatter(
            x=df[x_curve],
            y=df[y_curve],
            mode='markers',
            marker=dict(
                size=4,
                color=df[color_by] if color_by and color_by in df.columns else 'blue',
                colorscale='Viridis' if color_by else None,
                showscale=bool(color_by),
                colorbar=dict(title=color_by) if color_by else None
            ),
            text=df[depth_col],
            hovertemplate=f'{x_curve}: %{{x:.2f}}<br>' +
                         f'{y_curve}: %{{y:.2f}}<br>' +
                         'Depth: %{text:.1f} m<extra></extra>'
        )
        
        fig.add_trace(scatter)
        
        fig.update_layout(
            title=f'Crossplot: {x_curve} vs {y_curve}',
            xaxis=dict(title=x_curve),
            yaxis=dict(title=y_curve),
            height=600
        )
        
        self.logger.info(f"Created crossplot: {x_curve} vs {y_curve}")
        return fig
    
    def plot_multi_well_comparison(self, wells_data: Dict[str, pd.DataFrame],
                                  curve: str = 'GR',
                                  depth_col: str = 'DEPT',
                                  colorscale: str = 'Viridis') -> go.Figure:
        """
        Compare the same curve across multiple wells.
        
        Args:
            wells_data: Dictionary mapping well names to DataFrames
            curve: Curve to compare
            depth_col: Depth column name
            colorscale: Plotly colorscale
            
        Returns:
            Plotly Figure object
        """
        fig = go.Figure()
        
        for i, (well_name, df) in enumerate(wells_data.items()):
            if curve in df.columns and depth_col in df.columns:
                fig.add_trace(go.Scatter(
                    x=df[curve],
                    y=df[depth_col],
                    mode='lines',
                    line=dict(width=1),
                    name=well_name
                ))
        
        fig.update_layout(
            title=f'Multi-Well Comparison: {curve}',
            xaxis=dict(title=curve),
            yaxis=dict(title='Depth (m)', autorange='reversed'),
            height=800
        )
        
        self.logger.info(f"Compared {len(wells_data)} wells for curve {curve}")
        return fig
    
    def plot_depth_plot(self, df: pd.DataFrame,
                       curves: List[str],
                       depth_col: str = 'DEPT',
                       depth_range: Optional[Tuple[float, float]] = None) -> go.Figure:
        """
        Create depth plot with multiple curves on same axis.
        
        Args:
            df: DataFrame with well log data
            curves: List of curves to plot
            depth_col: Depth column name
            depth_range: Optional (min_depth, max_depth) tuple
            
        Returns:
            Plotly Figure object
        """
        fig = go.Figure()
        
        # Filter by depth range if specified
        plot_df = df.copy()
        if depth_range:
            plot_df = plot_df[(plot_df[depth_col] >= depth_range[0]) & 
                             (plot_df[depth_col] <= depth_range[1])]
        
        for curve in curves:
            if curve in plot_df.columns:
                fig.add_trace(go.Scatter(
                    x=plot_df[curve],
                    y=plot_df[depth_col],
                    mode='lines',
                    name=curve
                ))
        
        fig.update_layout(
            title='Depth Plot',
            xaxis=dict(title='Value'),
            yaxis=dict(title='Depth (m)', autorange='reversed'),
            height=800
        )
        
        self.logger.info(f"Created depth plot with {len(curves)} curves")
        return fig
    
    def add_annotation_to_track(self, fig: go.Figure,
                              depth: float,
                              value: float,
                              text: str,
                              col: int = 1) -> go.Figure:
        """
        Add annotation to a track.
        
        Args:
            fig: Plotly Figure object
            depth: Depth for annotation
            value: Value for annotation
            text: Annotation text
            col: Track column number
            
        Returns:
            Updated Figure object
        """
        fig.add_annotation(
            x=value,
            y=depth,
            text=text,
            showarrow=True,
            arrowhead=2,
            ax=20,
            ay=-30,
            xref=f'x{col}' if col > 1 else 'x',
            yref=f'y{col}' if col > 1 else 'y'
        )
        
        self.logger.info(f"Added annotation at depth {depth}")
        return fig
    
    def create_log_header(self, df: pd.DataFrame,
                        well_name: str,
                        metadata: Optional[Dict] = None) -> Dict:
        """
        Create log header information.
        
        Args:
            df: DataFrame with well log data
            well_name: Well name
            metadata: Optional metadata dictionary
            
        Returns:
            Dictionary with header information
        """
        header = {
            'well_name': well_name,
            'depth_range': (df['DEPT'].min(), df['DEPT'].max()) if 'DEPT' in df.columns else None,
            'num_curves': len(df.columns),
            'curves': list(df.columns)
        }
        
        if metadata:
            header.update(metadata)
        
        return header
    
    def export_log_plot(self, fig: go.Figure,
                       output_path: str,
                       width: int = 1200,
                       height: int = 800) -> None:
        """
        Export log plot to image file.
        
        Args:
            fig: Plotly Figure object
            output_path: Output image file path
            width: Image width
            height: Image height
        """
        fig.write_image(output_path, width=width, height=height)
        self.logger.info(f"Exported log plot to {output_path}")
