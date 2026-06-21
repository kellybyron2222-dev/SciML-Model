"""
Well log data loader for Western Canada subsurface characterization.
Supports LAS file format loading from AER and BCOGC sources.
"""

import lasio
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import re
from datetime import datetime

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.coordinates import CoordinateTransformer, RegionalBounds, is_in_western_canada
from utils.file_io import FileManager, DataLoader, DataSaver, CacheManager
from utils.logging import SciMLLogger


class WellLogLoader:
    """Load and process well log data from LAS files."""
    
    # Standard curve mnemonics for Western Canada
    STANDARD_CURVES = {
        'GR': 'Gamma Ray',
        'CAL': 'Caliper',
        'SP': 'Spontaneous Potential',
        'RES': 'Resistivity',
        'RD': 'Deep Resistivity',
        'RS': 'Shallow Resistivity',
        'RHOB': 'Bulk Density',
        'NPHI': 'Neutron Porosity',
        'DT': 'Sonic Travel Time',
        'PE': 'Photoelectric Effect',
        'PHIT': 'Total Porosity',
        'PHIE': 'Effective Porosity',
        'SW': 'Water Saturation',
        'VSH': 'Shale Volume',
    }
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize well log loader.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("well_loader")
        self.file_manager = FileManager()
        self.cache_manager = CacheManager()
        self.coord_transformer = CoordinateTransformer()
    
    def load_las_file(self, file_path: str) -> lasio.LASFile:
        """
        Load a single LAS file.
        
        Args:
            file_path: Path to LAS file
            
        Returns:
            LASFile object
        """
        try:
            las = lasio.read(file_path)
            self.logger.info(f"Loaded LAS file: {file_path}")
            return las
        except Exception as e:
            self.logger.error(f"Error loading LAS file {file_path}: {str(e)}")
            raise
    
    def extract_well_metadata(self, las: lasio.LASFile) -> Dict:
        """
        Extract metadata from LAS file.
        
        Args:
            las: LASFile object
            
        Returns:
            Dictionary of well metadata
        """
        metadata = {
            'well_name': las.well.STAT.value if las.well.STAT else None,
            'uwi': las.well.UWI.value if las.well.UWI else None,
            'field': las.well.FLD.value if las.well.FLD else None,
            'county': las.well.CNTY.value if las.well.CNTY else None,
            'state': las.well.ST.value if las.well.ST else None,
            'country': las.well.CTRY.value if las.well.CTRY else None,
            'latitude': las.well.LAT.value if las.well.LAT else None,
            'longitude': las.well.LON.value if las.well.LON else None,
            'elevation': las.well.ELEV.value if las.well.ELEV else None,
            'surface_latitude': las.well.SLAT.value if las.well.SLAT else None,
            'surface_longitude': las.well.SLON.value if las.well.SLON else None,
            'start_date': str(las.well.STRT.value) if las.well.STRT else None,
            'null_value': las.well.NULL.value if las.well.NULL else -999.25,
            'company': las.well.COMP.value if las.well.COMP else None,
            'service_company': las.well.SRVC.value if las.well.SRVC else None,
        }
        
        # Validate coordinates
        if metadata['latitude'] and metadata['longitude']:
            if not is_in_western_canada(metadata['longitude'], metadata['latitude']):
                self.logger.warning(
                    f"Well {metadata['well_name']} coordinates outside Western Canada bounds"
                )
        
        return metadata
    
    def extract_log_data(self, las: lasio.LASFile) -> pd.DataFrame:
        """
        Extract log data from LAS file as DataFrame.
        
        Args:
            las: LASFile object
            
        Returns:
            DataFrame with log curves
        """
        df = las.df()
        
        # Add depth column if not present
        if 'DEPT' not in df.columns and las.depth_m:
            df['DEPT'] = las.depth_m
        
        # Replace null values with NaN
        null_value = las.well.NULL.value if las.well.NULL else -999.25
        df = df.replace(null_value, np.nan)
        
        # Replace other common null values
        df = df.replace([-999.25, -999.0, -999, 999.25, 999.0, 999], np.nan)
        
        return df
    
    def standardize_curve_names(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardize curve names to common mnemonics.
        
        Args:
            df: DataFrame with original curve names
            
        Returns:
            DataFrame with standardized curve names
        """
        # Create mapping for common variations
        curve_mapping = {}
        for col in df.columns:
            col_upper = col.upper()
            for standard, description in self.STANDARD_CURVES.items():
                if standard in col_upper or col_upper in standard:
                    curve_mapping[col] = standard
                    break
        
        # Rename columns
        if curve_mapping:
            df = df.rename(columns=curve_mapping)
            self.logger.info(f"Standardized curve names: {curve_mapping}")
        
        return df
    
    def validate_log_data(self, df: pd.DataFrame, 
                        required_curves: List[str] = None) -> Tuple[bool, List[str]]:
        """
        Validate log data for required curves and data quality.
        
        Args:
            df: DataFrame with log data
            required_curves: List of required curve names
            
        Returns:
            Tuple of (is_valid, missing_curves)
        """
        required_curves = required_curves or ['GR', 'RHOB', 'NPHI']
        missing_curves = []
        
        for curve in required_curves:
            if curve not in df.columns:
                missing_curves.append(curve)
            elif df[curve].isna().all():
                missing_curves.append(f"{curve} (all NaN)")
        
        is_valid = len(missing_curves) == 0
        
        if not is_valid:
            self.logger.warning(f"Missing required curves: {missing_curves}")
        
        return is_valid, missing_curves
    
    def load_well_directory(self, directory: str, 
                           pattern: str = "*.las",
                           recursive: bool = True) -> Dict[str, Dict]:
        """
        Load all LAS files from a directory.
        
        Args:
            directory: Directory path
            pattern: File pattern to match
            recursive: Search subdirectories
            
        Returns:
            Dictionary mapping file paths to well data
        """
        well_data = {}
        dir_path = Path(directory)
        
        if recursive:
            las_files = list(dir_path.rglob(pattern))
        else:
            las_files = list(dir_path.glob(pattern))
        
        self.logger.info(f"Found {len(las_files)} LAS files in {directory}")
        
        for las_file in las_files:
            try:
                las = self.load_las_file(str(las_file))
                metadata = self.extract_well_metadata(las)
                log_data = self.extract_log_data(las)
                log_data = self.standardize_curve_names(log_data)
                
                well_data[str(las_file)] = {
                    'metadata': metadata,
                    'log_data': log_data,
                    'las_object': las
                }
                
            except Exception as e:
                self.logger.error(f"Error processing {las_file}: {str(e)}")
                continue
        
        self.logger.info(f"Successfully loaded {len(well_data)} wells")
        return well_data
    
    def filter_wells_by_region(self, well_data: Dict[str, Dict],
                              region: str = "alberta") -> Dict[str, Dict]:
        """
        Filter wells by geographic region.
        
        Args:
            well_data: Dictionary of well data
            region: Region name (alberta, british_columbia, etc.)
            
        Returns:
            Filtered dictionary of well data
        """
        bounds = RegionalBounds.get_bounds(region)
        filtered_wells = {}
        
        for file_path, well in well_data.items():
            lat = well['metadata'].get('latitude')
            lon = well['metadata'].get('longitude')
            
            if lat and lon:
                lat_min, lat_max, lon_min, lon_max = bounds
                if (lat_min <= lat <= lat_max) and (lon_min <= lon <= lon_max):
                    filtered_wells[file_path] = well
        
        self.logger.info(f"Filtered to {len(filtered_wells)} wells in {region}")
        return filtered_wells
    
    def calculate_derived_curves(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Calculate derived curves from standard log data.
        
        Args:
            df: DataFrame with standard curves
            
        Returns:
            DataFrame with additional derived curves
        """
        # Shale volume from gamma ray
        if 'GR' in df.columns:
            gr_min = df['GR'].min()
            gr_max = df['GR'].max()
            if gr_max > gr_min:
                df['VSH_GR'] = (df['GR'] - gr_min) / (gr_max - gr_min)
        
        # Density porosity
        if 'RHOB' in df.columns:
            matrix_density = 2.65  # g/cc for sandstone
            fluid_density = 1.0   # g/cc for water
            df['PHID'] = (matrix_density - df['RHOB']) / (matrix_density - fluid_density)
        
        # Neutron-density porosity crossover
        if 'NPHI' in df.columns and 'PHID' in df.columns:
            df['PHIX'] = (df['NPHI'] + df['PHID']) / 2
        
        # Acoustic impedance
        if 'DT' in df.columns and 'RHOB' in df.columns:
            df['AI'] = 1e6 / (df['DT'] * df['RHOB'])  # in kg/(m^2*s)
        
        return df
    
    def save_well_data(self, well_data: Dict[str, Dict], 
                      output_dir: str,
                      format: str = "parquet") -> None:
        """
        Save well data to disk.
        
        Args:
            well_data: Dictionary of well data
            output_dir: Output directory
            format: Output format (parquet, csv, pickle)
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for file_path, well in well_data.items():
            well_name = well['metadata'].get('well_name', 'unknown')
            well_name = re.sub(r'[^\w\-_\. ]', '_', well_name)
            
            if format == "parquet":
                output_file = output_path / f"{well_name}.parquet"
                DataSaver.save_parquet(well['log_data'], str(output_file))
            elif format == "csv":
                output_file = output_path / f"{well_name}.csv"
                DataSaver.save_csv(well['log_data'], str(output_file), index=False)
            elif format == "pickle":
                output_file = output_path / f"{well_name}.pkl"
                DataSaver.save_pickle(well, str(output_file))
        
        self.logger.info(f"Saved {len(well_data)} wells to {output_dir}")


class WellLogDatabase:
    """Database interface for well log data."""
    
    def __init__(self, data_dir: str = "data/processed/wells",
                 logger: Optional[SciMLLogger] = None):
        """
        Initialize well log database.
        
        Args:
            data_dir: Directory containing processed well data
            logger: Logger instance
        """
        self.data_dir = Path(data_dir)
        self.logger = logger or SciMLLogger("well_database")
        self.file_manager = FileManager()
        self.well_index = {}
        self._build_index()
    
    def _build_index(self) -> None:
        """Build index of available wells."""
        if not self.data_dir.exists():
            self.logger.warning(f"Data directory does not exist: {self.data_dir}")
            return
        
        for well_file in self.data_dir.glob("*.parquet"):
            well_name = well_file.stem
            self.well_index[well_name] = {
                'file_path': str(well_file),
                'file_size': well_file.stat().st_size,
                'modified_time': datetime.fromtimestamp(well_file.stat().st_mtime)
            }
        
        self.logger.info(f"Built index with {len(self.well_index)} wells")
    
    def get_well_list(self) -> List[str]:
        """
        Get list of available wells.
        
        Returns:
            List of well names
        """
        return list(self.well_index.keys())
    
    def load_well(self, well_name: str) -> pd.DataFrame:
        """
        Load well data by name.
        
        Args:
            well_name: Name of well
            
        Returns:
            DataFrame with well log data
        """
        if well_name not in self.well_index:
            raise ValueError(f"Well not found: {well_name}")
        
        file_path = self.well_index[well_name]['file_path']
        return DataLoader.load_parquet(file_path)
    
    def load_multiple_wells(self, well_names: List[str]) -> Dict[str, pd.DataFrame]:
        """
        Load multiple wells.
        
        Args:
            well_names: List of well names
            
        Returns:
            Dictionary mapping well names to DataFrames
        """
        well_data = {}
        for well_name in well_names:
            try:
                well_data[well_name] = self.load_well(well_name)
            except Exception as e:
                self.logger.error(f"Error loading well {well_name}: {str(e)}")
        return well_data
    
    def filter_by_curves(self, required_curves: List[str]) -> List[str]:
        """
        Filter wells that contain required curves.
        
        Args:
            required_curves: List of required curve names
            
        Returns:
            List of well names with required curves
        """
        valid_wells = []
        
        for well_name in self.well_index.keys():
            try:
                df = self.load_well(well_name)
                if all(curve in df.columns for curve in required_curves):
                    valid_wells.append(well_name)
            except Exception as e:
                self.logger.error(f"Error checking well {well_name}: {str(e)}")
        
        self.logger.info(f"Found {len(valid_wells)} wells with required curves")
        return valid_wells
    
    def get_statistics(self) -> Dict:
        """
        Get database statistics.
        
        Returns:
            Dictionary of statistics
        """
        return {
            'total_wells': len(self.well_index),
            'total_size_mb': sum(w['file_size'] for w in self.well_index.values()) / (1024**2),
            'well_names': list(self.well_index.keys())
        }


def load_aer_well_data(data_dir: str, 
                      region: str = "alberta",
                      logger: Optional[SciMLLogger] = None) -> WellLogDatabase:
    """
    Convenience function to load AER well data.
    
    Args:
        data_dir: Directory containing LAS files
        region: Region to filter by
        logger: Logger instance
        
    Returns:
        WellLogDatabase instance
    """
    loader = WellLogLoader(logger)
    
    # Load all wells
    well_data = loader.load_well_directory(data_dir)
    
    # Filter by region
    well_data = loader.filter_wells_by_region(well_data, region)
    
    # Process and save
    processed_dir = f"data/processed/wells/{region}"
    loader.save_well_data(well_data, processed_dir, format="parquet")
    
    # Create database
    return WellLogDatabase(processed_dir, logger)
