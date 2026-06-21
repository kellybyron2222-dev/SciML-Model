"""
Seismic data loader for Western Canada subsurface characterization.
Supports SEGY format loading and seismic attribute extraction for processed seismic data.
"""

import segyio
import numpy as np
import pandas as pd
import xarray as xr
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import re
from datetime import datetime

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.coordinates import CoordinateTransformer, RegionalBounds
from utils.file_io import FileManager, DataLoader, DataSaver, CacheManager
from utils.logging import SciMLLogger


class SeismicLoader:
    """Load and process seismic data from SEGY files."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize seismic loader.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("seismic_loader")
        self.file_manager = FileManager()
        self.cache_manager = CacheManager()
        self.coord_transformer = CoordinateTransformer()
    
    def load_segy_file(self, file_path: str) -> segyio.SegyFile:
        """
        Load a SEGY file.
        
        Args:
            file_path: Path to SEGY file
            
        Returns:
            SegyFile object
        """
        try:
            segy = segyio.open(file_path, "r")
            self.logger.info(f"Loaded SEGY file: {file_path}")
            self.logger.info(f"Traces: {len(segy.trace)}, Samples: {len(segy.samples[0])}")
            return segy
        except Exception as e:
            self.logger.error(f"Error loading SEGY file {file_path}: {str(e)}")
            raise
    
    def extract_seismic_metadata(self, segy: segyio.SegyFile) -> Dict:
        """
        Extract metadata from SEGY file.
        
        Args:
            segy: SegyFile object
            
        Returns:
            Dictionary of seismic metadata
        """
        # Extract text header
        text_header = segyio.tools.wrap(segy.text[0])
        
        # Extract binary header information
        metadata = {
            'num_traces': len(segy.trace),
            'num_samples': len(segy.samples[0]),
            'sample_interval': segy.bin[segyio.BinField.Interval] / 1000.0,  # Convert to ms
            'text_header': text_header,
            'source': segy.bin[segyio.BinField.Source] if hasattr(segy.bin, segyio.BinField.Source) else None,
            'measurement_system': segy.bin[segyio.BinField.MeasurementSystem] if hasattr(segy.bin, segyio.BinField.MeasurementSystem) else None,
        }
        
        # Extract trace header statistics
        trace_headers = []
        for i in range(min(100, len(segy.trace))):  # Sample first 100 traces
            header = {}
            for key in segyio.tracefield.keys:
                try:
                    header[key.name] = segy.header[i][key]
                except:
                    pass
            trace_headers.append(header)
        
        # Calculate coordinate statistics
        source_x = [h['SourceX'] for h in trace_headers if 'SourceX' in h and h['SourceX'] is not None]
        source_y = [h['SourceY'] for h in trace_headers if 'SourceY' in h and h['SourceY'] is not None]
        
        if source_x and source_y:
            metadata['source_x_range'] = (min(source_x), max(source_x))
            metadata['source_y_range'] = (min(source_y), max(source_y))
        
        return metadata
    
    def extract_seismic_data(self, segy: segyio.SegyFile) -> np.ndarray:
        """
        Extract seismic data as numpy array.
        
        Args:
            segy: SegyFile object
            
        Returns:
            3D numpy array (traces, samples)
        """
        # Read all traces
        data = np.zeros((len(segy.trace), len(segy.samples[0])))
        
        for i, trace in enumerate(segy.trace):
            data[i, :] = trace
        
        self.logger.info(f"Extracted seismic data with shape: {data.shape}")
        return data
    
    def extract_seismic_data_xarray(self, segy: segyio.SegyFile) -> xr.Dataset:
        """
        Extract seismic data as xarray Dataset with coordinates.
        
        Args:
            segy: SegyFile object
            
        Returns:
            xarray Dataset
        """
        # Extract data
        data = self.extract_seismic_data(segy)
        
        # Extract coordinates from trace headers
        source_x = []
        source_y = []
        cdp_x = []
        cdp_y = []
        
        for i in range(len(segy.trace)):
            header = segy.header[i]
            source_x.append(header[segyio.TraceField.SourceX])
            source_y.append(header[segyio.TraceField.SourceY])
            cdp_x.append(header[segyio.TraceField.CDP_X])
            cdp_y.append(header[segyio.TraceField.CDP_Y])
        
        # Create coordinates
        coords = {
            'trace': np.arange(len(segy.trace)),
            'sample': segy.samples[0],
            'source_x': ('trace', source_x),
            'source_y': ('trace', source_y),
            'cdp_x': ('trace', cdp_x),
            'cdp_y': ('trace', cdp_y),
        }
        
        # Create dataset
        ds = xr.Dataset(
            {'amplitude': (['trace', 'sample'], data)},
            coords=coords
        )
        
        return ds
    
    def calculate_seismic_attributes(self, data: np.ndarray, 
                                   sample_interval: float) -> Dict[str, np.ndarray]:
        """
        Calculate seismic attributes from amplitude data.
        
        Args:
            data: 2D seismic data (traces, samples)
            sample_interval: Sample interval in seconds
            
        Returns:
            Dictionary of attribute arrays
        """
        attributes = {}
        
        # RMS amplitude
        attributes['rms'] = np.sqrt(np.mean(data**2, axis=1))
        
        # Mean amplitude
        attributes['mean_amplitude'] = np.mean(data, axis=1)
        
        # Peak amplitude
        attributes['peak_amplitude'] = np.max(data, axis=1)
        
        # Trough amplitude
        attributes['trough_amplitude'] = np.min(data, axis=1)
        
        # Energy
        attributes['energy'] = np.sum(data**2, axis=1)
        
        # Instantaneous phase (requires Hilbert transform)
        try:
            from scipy.signal import hilbert
            analytic_signal = hilbert(data, axis=1)
            attributes['instantaneous_phase'] = np.unwrap(np.angle(analytic_signal), axis=1)
            attributes['instantaneous_amplitude'] = np.abs(analytic_signal)
            attributes['instantaneous_frequency'] = np.diff(attributes['instantaneous_phase'], axis=1) / (2 * np.pi * sample_interval)
        except ImportError:
            self.logger.warning("scipy not available, skipping instantaneous attributes")
        
        # Spectral attributes (using FFT)
        try:
            fft_data = np.fft.fft(data, axis=1)
            freqs = np.fft.fftfreq(data.shape[1], d=sample_interval)
            
            # Dominant frequency
            dominant_freq_idx = np.argmax(np.abs(fft_data), axis=1)
            attributes['dominant_frequency'] = freqs[dominant_freq_idx]
            
            # Spectral centroid
            magnitude = np.abs(fft_data)
            spectral_centroid = np.sum(freqs * magnitude, axis=1) / np.sum(magnitude, axis=1)
            attributes['spectral_centroid'] = spectral_centroid
        except Exception as e:
            self.logger.warning(f"Error calculating spectral attributes: {str(e)}")
        
        self.logger.info(f"Calculated {len(attributes)} seismic attributes")
        return attributes
    
    def filter_by_region(self, segy: segyio.SegyFile,
                        region: str = "alberta") -> np.ndarray:
        """
        Filter seismic traces by geographic region.
        
        Args:
            segy: SegyFile object
            region: Region name
            
        Returns:
            Boolean array indicating which traces are in region
        """
        bounds = RegionalBounds.get_bounds(region)
        lat_min, lat_max, lon_min, lon_max = bounds
        
        # Extract coordinates
        in_region = []
        
        for i in range(len(segy.trace)):
            header = segy.header[i]
            x = header[segyio.TraceField.SourceX]
            y = header[segyio.TraceField.SourceY]
            
            # Convert to lat/lon if in projected coordinates
            if x is not None and y is not None:
                try:
                    lon, lat = self.coord_transformer.transform_inverse(x, y)
                    if (lat_min <= lat <= lat_max) and (lon_min <= lon <= lon_max):
                        in_region.append(True)
                    else:
                        in_region.append(False)
                except:
                    in_region.append(False)
            else:
                in_region.append(False)
        
        in_region_array = np.array(in_region)
        self.logger.info(f"Filtered to {np.sum(in_region_array)} traces in {region}")
        return in_region_array
    
    def load_seismic_directory(self, directory: str,
                              pattern: str = "*.sgy",
                              recursive: bool = True) -> Dict[str, Dict]:
        """
        Load all SEGY files from a directory.
        
        Args:
            directory: Directory path
            pattern: File pattern to match
            recursive: Search subdirectories
            
        Returns:
            Dictionary mapping file paths to seismic data
        """
        seismic_data = {}
        dir_path = Path(directory)
        
        if recursive:
            segy_files = list(dir_path.rglob(pattern))
        else:
            segy_files = list(dir_path.glob(pattern))
        
        self.logger.info(f"Found {len(segy_files)} SEGY files in {directory}")
        
        for segy_file in segy_files:
            try:
                segy = self.load_segy_file(str(segy_file))
                metadata = self.extract_seismic_metadata(segy)
                data = self.extract_seismic_data(segy)
                data_xr = self.extract_seismic_data_xarray(segy)
                
                seismic_data[str(segy_file)] = {
                    'metadata': metadata,
                    'data': data,
                    'data_xarray': data_xr,
                    'segy_object': segy
                }
                
                segy.close()
                
            except Exception as e:
                self.logger.error(f"Error processing {segy_file}: {str(e)}")
                continue
        
        self.logger.info(f"Successfully loaded {len(seismic_data)} seismic files")
        return seismic_data
    
    def save_seismic_data(self, seismic_data: Dict[str, Dict],
                         output_dir: str,
                         format: str = "netcdf") -> None:
        """
        Save seismic data to disk.
        
        Args:
            seismic_data: Dictionary of seismic data
            output_dir: Output directory
            format: Output format (netcdf, parquet, numpy)
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for file_path, seismic in seismic_data.items():
            # Generate filename from original path
            original_name = Path(file_path).stem
            output_file = output_path / f"{original_name}"
            
            if format == "netcdf":
                # Save as NetCDF (preserves xarray structure)
                output_file = output_file.with_suffix('.nc')
                DataSaver.save_netcdf(seismic['data_xarray'], str(output_file))
                
            elif format == "numpy":
                # Save as numpy arrays
                output_file_data = output_file.with_suffix('_data.npy')
                output_file_attrs = output_file.with_suffix('_attrs.npz')
                
                DataSaver.save_npy(seismic['data'], str(output_file_data))
                
                # Save attributes
                attributes = self.calculate_seismic_attributes(
                    seismic['data'], 
                    seismic['metadata']['sample_interval'] / 1000.0
                )
                np.savez(str(output_file_attrs), **attributes)
                
            elif format == "parquet":
                # Save as parquet (flatten for tabular format)
                df = seismic['data_xarray'].to_dataframe().reset_index()
                output_file = output_file.with_suffix('.parquet')
                DataSaver.save_parquet(df, str(output_file))
        
        self.logger.info(f"Saved {len(seismic_data)} seismic files to {output_dir}")


class SeismicDatabase:
    """Database interface for seismic data."""
    
    def __init__(self, data_dir: str = "data/processed/seismic",
                 logger: Optional[SciMLLogger] = None):
        """
        Initialize seismic database.
        
        Args:
            data_dir: Directory containing processed seismic data
            logger: Logger instance
        """
        self.data_dir = Path(data_dir)
        self.logger = logger or SciMLLogger("seismic_database")
        self.file_manager = FileManager()
        self.seismic_index = {}
        self._build_index()
    
    def _build_index(self) -> None:
        """Build index of available seismic files."""
        if not self.data_dir.exists():
            self.logger.warning(f"Data directory does not exist: {self.data_dir}")
            return
        
        for seismic_file in self.data_dir.glob("*.nc"):
            survey_name = seismic_file.stem
            self.seismic_index[survey_name] = {
                'file_path': str(seismic_file),
                'file_size': seismic_file.stat().st_size,
                'modified_time': datetime.fromtimestamp(seismic_file.stat().st_mtime),
                'format': 'netcdf'
            }
        
        for seismic_file in self.data_dir.glob("*_data.npy"):
            survey_name = seismic_file.stem.replace('_data', '')
            if survey_name not in self.seismic_index:
                self.seismic_index[survey_name] = {
                    'file_path': str(seismic_file),
                    'file_size': seismic_file.stat().st_size,
                    'modified_time': datetime.fromtimestamp(seismic_file.stat().st_mtime),
                    'format': 'numpy'
                }
        
        self.logger.info(f"Built index with {len(self.seismic_index)} seismic surveys")
    
    def get_survey_list(self) -> List[str]:
        """
        Get list of available seismic surveys.
        
        Returns:
            List of survey names
        """
        return list(self.seismic_index.keys())
    
    def load_survey(self, survey_name: str) -> xr.Dataset:
        """
        Load seismic survey by name.
        
        Args:
            survey_name: Name of seismic survey
            
        Returns:
            xarray Dataset with seismic data
        """
        if survey_name not in self.seismic_index:
            raise ValueError(f"Seismic survey not found: {survey_name}")
        
        survey_info = self.seismic_index[survey_name]
        file_path = survey_info['file_path']
        
        if survey_info['format'] == 'netcdf':
            return DataLoader.load_netcdf(file_path)
        elif survey_info['format'] == 'numpy':
            data = DataLoader.load_npy(file_path)
            # Convert to xarray (simplified)
            return xr.Dataset({'amplitude': data})
        else:
            raise ValueError(f"Unsupported format: {survey_info['format']}")
    
    def get_statistics(self) -> Dict:
        """
        Get database statistics.
        
        Returns:
            Dictionary of statistics
        """
        return {
            'total_surveys': len(self.seismic_index),
            'total_size_mb': sum(s['file_size'] for s in self.seismic_index.values()) / (1024**2),
            'survey_names': list(self.seismic_index.keys())
        }


def load_seismic_data(data_dir: str,
                     region: str = "alberta",
                     logger: Optional[SciMLLogger] = None) -> SeismicDatabase:
    """
    Convenience function to load seismic data.
    
    Args:
        data_dir: Directory containing SEGY files
        region: Region to filter by
        logger: Logger instance
        
    Returns:
        SeismicDatabase instance
    """
    loader = SeismicLoader(logger)
    
    # Load all seismic files
    seismic_data = loader.load_seismic_directory(data_dir)
    
    # Process and save
    processed_dir = f"data/processed/seismic/{region}"
    loader.save_seismic_data(seismic_data, processed_dir, format="netcdf")
    
    # Create database
    return SeismicDatabase(processed_dir, logger)
