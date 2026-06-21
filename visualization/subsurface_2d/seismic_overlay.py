"""
Seismic overlay module for 2D subsurface view.
Handles seismic data visualization and overlay on cross-sections.
"""

import numpy as np
import pandas as pd
import xarray as xr
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from typing import Dict, List, Optional, Tuple, Union
from scipy.signal import spectrogram

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.logging import SciMLLogger


class SeismicOverlay:
    """Overlay seismic data on cross-sections and well logs."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize seismic overlay.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("seismic_overlay")
    
    def plot_seismic_section(self, seismic_data: np.ndarray,
                           time_coords: np.ndarray,
                           trace_coords: np.ndarray,
                           display_mode: str = 'wiggle',
                           gain: float = 1.0,
                           colorscale: str = 'RdBu') -> go.Figure:
        """
        Plot seismic section.
        
        Args:
            seismic_data: 2D seismic data (traces, time)
            time_coords: Time coordinate array
            trace_coords: Trace coordinate array
            display_mode: Display mode ('wiggle', 'heatmap', 'variable_density')
            gain: Gain factor for amplitude
            colorscale: Plotly colorscale for heatmap
            
        Returns:
            Plotly Figure object
        """
        fig = go.Figure()
        
        if display_mode == 'wiggle':
            # Wiggle plot
            for i in range(seismic_data.shape[0]):
                trace = seismic_data[i, :] * gain
                fig.add_trace(go.Scatter(
                    x=trace + i,  # Offset traces
                    y=time_coords,
                    mode='lines',
                    line=dict(width=0.5, color='black'),
                    showlegend=False,
                    hoverinfo='skip'
                ))
            
            # Add fill for positive amplitudes
            for i in range(seismic_data.shape[0]):
                trace = seismic_data[i, :] * gain
                positive_trace = np.maximum(trace, 0)
                fig.add_trace(go.Scatter(
                    x=positive_trace + i,
                    y=time_coords,
                    mode='none',
                    fill='tozeroy',
                    fillcolor='black',
                    opacity=0.3,
                    showlegend=False,
                    hoverinfo='skip'
                ))
        
        elif display_mode == 'heatmap':
            # Heatmap display
            fig.add_trace(go.Heatmap(
                z=seismic_data * gain,
                x=trace_coords,
                y=time_coords,
                colorscale=colorscale,
                zmid=0,
                colorbar=dict(title='Amplitude')
            ))
        
        elif display_mode == 'variable_density':
            # Variable density (combination of wiggle and color)
            fig.add_trace(go.Heatmap(
                z=seismic_data * gain,
                x=trace_coords,
                y=time_coords,
                colorscale=colorscale,
                zmid=0,
                opacity=0.7,
                colorbar=dict(title='Amplitude')
            ))
        
        fig.update_layout(
            title='Seismic Section',
            xaxis=dict(title='Trace Number'),
            yaxis=dict(title='Time (s)', autorange='reversed'),
            height=600
        )
        
        self.logger.info(f"Plotted seismic section in {display_mode} mode")
        return fig
    
    def overlay_seismic_on_well_log(self, fig: go.Figure,
                                   seismic_data: np.ndarray,
                                   time_coords: np.ndarray,
                                   well_data: pd.DataFrame,
                                   depth_col: str = 'DEPT',
                                   time_depth_relation: Optional[callable] = None,
                                   opacity: float = 0.5) -> go.Figure:
        """
        Overlay seismic data on well log plot.
        
        Args:
            fig: Plotly Figure object with well log
            seismic_data: 2D seismic data
            time_coords: Time coordinate array
            well_data: DataFrame with well log data
            depth_col: Depth column name
            time_depth_relation: Function to convert time to depth
            opacity: Overlay opacity
            
        Returns:
            Updated Figure object
        """
        # Convert time to depth if relation provided
        if time_depth_relation:
            depth_coords = time_depth_relation(time_coords)
        else:
            # Assume linear relationship (simplified)
            depth_coords = time_coords * 2000  # 2000 m/s velocity
        
        # Add seismic as heatmap overlay
        fig.add_trace(go.Heatmap(
            z=seismic_data,
            x=depth_coords,
            y=np.arange(seismic_data.shape[0]),
            colorscale='RdBu',
            zmid=0,
            opacity=opacity,
            showscale=False,
            xaxis='x',
            yaxis='y'
        ))
        
        self.logger.info("Overlaid seismic on well log")
        return fig
    
    def plot_seismic_attributes(self, attributes: Dict[str, np.ndarray],
                               time_coords: np.ndarray,
                               trace_coords: np.ndarray,
                               colorscale: str = 'Viridis') -> go.Figure:
        """
        Plot multiple seismic attributes.
        
        Args:
            attributes: Dictionary mapping attribute names to arrays
            time_coords: Time coordinate array
            trace_coords: Trace coordinate array
            colorscale: Plotly colorscale
            
        Returns:
            Plotly Figure object
        """
        num_attrs = len(attributes)
        fig = make_subplots(
            rows=1, cols=num_attrs,
            shared_yaxes=True,
            subplot_titles=list(attributes.keys()),
            horizontal_spacing=0.02
        )
        
        for i, (attr_name, attr_data) in enumerate(attributes.items()):
            fig.add_trace(
                go.Heatmap(
                    z=attr_data,
                    x=trace_coords,
                    y=time_coords,
                    colorscale=colorscale,
                    showscale=(i == 0)
                ),
                row=1, col=i+1
            )
        
        fig.update_layout(
            title='Seismic Attributes',
            yaxis=dict(title='Time (s)', autorange='reversed'),
            height=600
        )
        
        self.logger.info(f"Plotted {num_attrs} seismic attributes")
        return fig
    
    def plot_spectral_decomposition(self, seismic_data: np.ndarray,
                                  sample_rate: float,
                                  frequency_bands: List[Tuple[float, float]],
                                  trace_coords: np.ndarray) -> go.Figure:
        """
        Plot spectral decomposition of seismic data.
        
        Args:
            seismic_data: 2D seismic data (traces, samples)
            sample_rate: Sample rate in Hz
            frequency_bands: List of (min_freq, max_freq) tuples
            trace_coords: Trace coordinate array
            
        Returns:
            Plotly Figure object
        """
        num_bands = len(frequency_bands)
        fig = make_subplots(
            rows=1, cols=num_bands,
            shared_yaxes=True,
            subplot_titles=[f'{fmin}-{fmax} Hz' for fmin, fmax in frequency_bands],
            horizontal_spacing=0.02
        )
        
        for i, (fmin, fmax) in enumerate(frequency_bands):
            # Apply bandpass filter (simplified)
            from scipy.signal import butter, filtfilt
            
            nyquist = sample_rate / 2
            low = fmin / nyquist
            high = fmax / nyquist
            
            b, a = butter(4, [low, high], btype='band')
            
            filtered_data = np.zeros_like(seismic_data)
            for j in range(seismic_data.shape[0]):
                filtered_data[j, :] = filtfilt(b, a, seismic_data[j, :])
            
            # Plot filtered data
            fig.add_trace(
                go.Heatmap(
                    z=filtered_data,
                    x=trace_coords,
                    y=np.arange(seismic_data.shape[1]),
                    colorscale='RdBu',
                    zmid=0,
                    showscale=(i == 0)
                ),
                row=1, col=i+1
            )
        
        fig.update_layout(
            title='Spectral Decomposition',
            height=600
        )
        
        self.logger.info(f"Plotted spectral decomposition for {num_bands} bands")
        return fig
    
    def plot_avo_analysis(self, seismic_data: np.ndarray,
                         offsets: np.ndarray,
                         time_coords: np.ndarray) -> go.Figure:
        """
        Plot AVO (Amplitude vs Offset) analysis.
        
        Args:
            seismic_data: 3D seismic data (traces, time, offsets)
            offsets: Offset values
            time_coords: Time coordinate array
            
        Returns:
            Plotly Figure object
        """
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=['Seismic Gathers', 'AVO Gradient']
        )
        
        # Plot seismic gathers
        for i, offset in enumerate(offsets):
            fig.add_trace(
                go.Heatmap(
                    z=seismic_data[:, :, i],
                    x=np.arange(seismic_data.shape[0]),
                    y=time_coords,
                    colorscale='RdBu',
                    zmid=0,
                    showscale=False,
                    name=f'Offset {offset}'
                ),
                row=1, col=1
            )
        
        # Calculate AVO gradient (simplified)
        intercept = np.mean(seismic_data, axis=2)
        gradient = np.zeros_like(intercept)
        
        for i in range(seismic_data.shape[0]):
            for j in range(seismic_data.shape[1]):
                amplitudes = seismic_data[i, j, :]
                if len(amplitudes) > 1:
                    coeffs = np.polyfit(offsets, amplitudes, 1)
                    gradient[i, j] = coeffs[0]
        
        fig.add_trace(
            go.Heatmap(
                z=gradient,
                x=np.arange(seismic_data.shape[0]),
                y=time_coords,
                colorscale='RdBu',
                zmid=0,
                colorbar=dict(title='Gradient')
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title='AVO Analysis',
            yaxis=dict(title='Time (s)', autorange='reversed'),
            height=600
        )
        
        self.logger.info("Plotted AVO analysis")
        return fig
    
    def add_seismic_to_cross_section(self, fig: go.Figure,
                                    seismic_data: np.ndarray,
                                    x_coords: np.ndarray,
                                    depth_coords: np.ndarray,
                                    opacity: float = 0.5,
                                    colorscale: str = 'RdBu') -> go.Figure:
        """
        Add seismic data to cross-section plot.
        
        Args:
            fig: Plotly Figure object
            seismic_data: 2D seismic data
            x_coords: X coordinate array
            depth_coords: Depth coordinate array
            opacity: Overlay opacity
            colorscale: Plotly colorscale
            
        Returns:
            Updated Figure object
        """
        fig.add_trace(go.Heatmap(
            z=seismic_data,
            x=x_coords,
            y=depth_coords,
            colorscale=colorscale,
            zmid=0,
            opacity=opacity,
            showscale=False
        ))
        
        self.logger.info("Added seismic to cross-section")
        return fig
    
    def create_seismic_well_tie(self, seismic_data: np.ndarray,
                               well_data: pd.DataFrame,
                               synthetic_seismic: np.ndarray,
                               time_coords: np.ndarray,
                               depth_col: str = 'DEPT') -> go.Figure:
        """
        Create seismic-to-well tie visualization.
        
        Args:
            seismic_data: 2D seismic data around well
            well_data: DataFrame with well log data
            synthetic_seismic: Synthetic seismic from well logs
            time_coords: Time coordinate array
            depth_col: Depth column name
            
        Returns:
            Plotly Figure object
        """
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=['Real Seismic', 'Synthetic Seismic'],
            shared_yaxes=True
        )
        
        # Real seismic
        fig.add_trace(
            go.Heatmap(
                z=seismic_data,
                x=np.arange(seismic_data.shape[0]),
                y=time_coords,
                colorscale='RdBu',
                zmid=0,
                colorbar=dict(title='Amplitude')
            ),
            row=1, col=1
        )
        
        # Synthetic seismic
        fig.add_trace(
            go.Heatmap(
                z=synthetic_seismic,
                x=np.arange(synthetic_seismic.shape[0]),
                y=time_coords,
                colorscale='RdBu',
                zmid=0,
                showscale=False
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            title='Seismic-Well Tie',
            yaxis=dict(title='Time (s)', autorange='reversed'),
            height=600
        )
        
        self.logger.info("Created seismic-well tie visualization")
        return fig
    
    def export_seismic_plot(self, fig: go.Figure,
                           output_path: str,
                           width: int = 1200,
                           height: int = 800) -> None:
        """
        Export seismic plot to image file.
        
        Args:
            fig: Plotly Figure object
            output_path: Output image file path
            width: Image width
            height: Image height
        """
        fig.write_image(output_path, width=width, height=height)
        self.logger.info(f"Exported seismic plot to {output_path}")
