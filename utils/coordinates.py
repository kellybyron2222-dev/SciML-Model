"""
Coordinate transformation and spatial utilities for Western Canada subsurface data.
Handles coordinate system conversions, spatial operations, and regional bounds.
"""

import pyproj
from typing import Tuple, List, Optional
import numpy as np
from shapely.geometry import Point, Polygon, box


class CoordinateTransformer:
    """Handles coordinate system transformations for Canadian data."""
    
    # Common coordinate systems for Western Canada
    CRS_WGS84 = "EPSG:4326"  # Lat/Lon
    CRS_NAD83 = "EPSG:4269"  # North American Datum 1983
    CRS_UTM_ZONE_11N = "EPSG:32611"  # UTM Zone 11N (BC/AB border)
    CRS_UTM_ZONE_12N = "EPSG:32612"  # UTM Zone 12N (Central AB)
    CRS_ALBERS_EQUAL_AREA = "EPSG:3978"  # Statistics Canada Lambert
    CRS_NAD83_CSRS = "EPSG:4617"  # NAD83(CSRS)
    
    def __init__(self, source_crs: str = CRS_WGS84, target_crs: str = CRS_ALBERS_EQUAL_AREA):
        """
        Initialize coordinate transformer.
        
        Args:
            source_crs: Source coordinate reference system
            target_crs: Target coordinate reference system
        """
        self.source_crs = source_crs
        self.target_crs = target_crs
        self.transformer = pyproj.Transformer.from_crs(
            source_crs, target_crs, always_xy=True
        )
        self.inverse_transformer = pyproj.Transformer.from_crs(
            target_crs, source_crs, always_xy=True
        )
    
    def transform(self, x: float, y: float) -> Tuple[float, float]:
        """
        Transform coordinates from source to target CRS.
        
        Args:
            x: X coordinate (longitude if source is WGS84)
            y: Y coordinate (latitude if source is WGS84)
            
        Returns:
            Tuple of transformed (x, y) coordinates
        """
        return self.transformer.transform(x, y)
    
    def transform_inverse(self, x: float, y: float) -> Tuple[float, float]:
        """
        Transform coordinates from target to source CRS.
        
        Args:
            x: X coordinate in target CRS
            y: Y coordinate in target CRS
            
        Returns:
            Tuple of transformed (x, y) coordinates in source CRS
        """
        return self.inverse_transformer.transform(x, y)
    
    def transform_array(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Transform arrays of coordinates.
        
        Args:
            x: Array of X coordinates
            y: Array of Y coordinates
            
        Returns:
            Tuple of transformed (x, y) coordinate arrays
        """
        return self.transformer.transform(x, y)
    
    def auto_detect_utm_zone(self, lon: float, lat: float) -> str:
        """
        Automatically detect appropriate UTM zone for Western Canada.
        
        Args:
            lon: Longitude
            lat: Latitude
            
        Returns:
            EPSG code for appropriate UTM zone
        """
        # Western Canada spans UTM zones 9-12
        utm_zone = int((lon + 180) / 6) + 1
        utm_zone = max(9, min(12, utm_zone))  # Constrain to Western Canada zones
        
        if lat >= 0:
            return f"EPSG:326{utm_zone:02d}"  # Northern hemisphere
        else:
            return f"EPSG:327{utm_zone:02d}"  # Southern hemisphere


class RegionalBounds:
    """Defines and manages regional bounds for Western Canada."""
    
    # Predefined regional bounds (lat_min, lat_max, lon_min, lon_max)
    WESTERN_CANADA = (49.0, 60.0, -141.0, -95.0)
    ALBERTA = (49.0, 60.0, -120.0, -110.0)
    BRITISH_COLUMBIA = (49.0, 60.0, -141.0, -114.0)
    SASKATCHEWAN = (49.0, 60.0, -110.0, -101.0)
    
    # Specific regions of interest
    ATHABASCA = (54.0, 57.0, -111.0, -110.0)
    PEACE_RIVER = (56.0, 58.0, -120.0, -117.0)
    MONTNEY = (55.0, 57.0, -122.0, -119.0)
    
    @staticmethod
    def get_bounds(region_name: str) -> Tuple[float, float, float, float]:
        """
        Get bounds for a predefined region.
        
        Args:
            region_name: Name of the region
            
        Returns:
            Tuple of (lat_min, lat_max, lon_min, lon_max)
        """
        bounds_map = {
            'western_canada': RegionalBounds.WESTERN_CANADA,
            'alberta': RegionalBounds.ALBERTA,
            'british_columbia': RegionalBounds.BRITISH_COLUMBIA,
            'saskatchewan': RegionalBounds.SASKATCHEWAN,
            'athabasca': RegionalBounds.ATHABASCA,
            'peace_river': RegionalBounds.PEACE_RIVER,
            'montney': RegionalBounds.MONTNEY,
        }
        
        region_key = region_name.lower().replace(' ', '_')
        if region_key in bounds_map:
            return bounds_map[region_key]
        else:
            raise ValueError(f"Unknown region: {region_name}")
    
    @staticmethod
    def create_polygon(bounds: Tuple[float, float, float, float]) -> Polygon:
        """
        Create a Shapely polygon from bounds.
        
        Args:
            bounds: Tuple of (lat_min, lat_max, lon_min, lon_max)
            
        Returns:
            Shapely Polygon
        """
        lat_min, lat_max, lon_min, lon_max = bounds
        return box(lon_min, lat_min, lon_max, lat_max)
    
    @staticmethod
    def point_in_region(point: Tuple[float, float], 
                       region_bounds: Tuple[float, float, float, float]) -> bool:
        """
        Check if a point is within regional bounds.
        
        Args:
            point: Tuple of (lon, lat)
            region_bounds: Tuple of (lat_min, lat_max, lon_min, lon_max)
            
        Returns:
            True if point is within bounds
        """
        lon, lat = point
        lat_min, lat_max, lon_min, lon_max = region_bounds
        return (lat_min <= lat <= lat_max) and (lon_min <= lon <= lon_max)


class SpatialOperations:
    """Common spatial operations for subsurface data."""
    
    @staticmethod
    def calculate_distance(point1: Tuple[float, float], 
                         point2: Tuple[float, float],
                         crs: str = "EPSG:4326") -> float:
        """
        Calculate distance between two points.
        
        Args:
            point1: Tuple of (x, y) coordinates
            point2: Tuple of (x, y) coordinates
            crs: Coordinate reference system
            
        Returns:
            Distance in meters
        """
        if crs == "EPSG:4326":
            # Use geodesic calculation for lat/lon
            from pyproj import Geod
            geod = Geod(ellps="WGS84")
            _, _, distance = geod.inv(point1[0], point1[1], point2[0], point2[1])
            return distance
        else:
            # Euclidean distance for projected coordinates
            return np.sqrt((point2[0] - point1[0])**2 + (point2[1] - point1[1])**2)
    
    @staticmethod
    def create_grid(bounds: Tuple[float, float, float, float],
                   resolution: float,
                   crs: str = "EPSG:4326") -> Tuple[np.ndarray, np.ndarray]:
        """
        Create a regular grid within bounds.
        
        Args:
            bounds: Tuple of (x_min, x_max, y_min, y_max)
            resolution: Grid cell size
            crs: Coordinate reference system
            
        Returns:
            Tuple of (x_grid, y_grid) coordinate arrays
        """
        x_min, x_max, y_min, y_max = bounds
        x_coords = np.arange(x_min, x_max + resolution, resolution)
        y_coords = np.arange(y_min, y_max + resolution, resolution)
        x_grid, y_grid = np.meshgrid(x_coords, y_coords)
        return x_grid, y_grid
    
    @staticmethod
    def buffer_points(points: List[Tuple[float, float]],
                    buffer_distance: float,
                    crs: str = "EPSG:4326") -> List[Polygon]:
        """
        Create buffer polygons around points.
        
        Args:
            points: List of (x, y) coordinate tuples
            buffer_distance: Buffer radius
            crs: Coordinate reference system
            
        Returns:
            List of buffer polygons
        """
        # Transform to appropriate projected CRS for accurate buffering
        if crs == "EPSG:4326":
            transformer = CoordinateTransformer(crs, "EPSG:3978")
            projected_points = [transformer.transform(p[0], p[1]) for p in points]
            point_objects = [Point(p) for p in projected_points]
            buffered = [p.buffer(buffer_distance) for p in point_objects]
            return buffered
        else:
            point_objects = [Point(p) for p in points]
            return [p.buffer(buffer_distance) for p in point_objects]


def get_utm_zone_for_western_canada(lon: float, lat: float) -> int:
    """
    Get UTM zone number for a location in Western Canada.
    
    Args:
        lon: Longitude
        lat: Latitude
        
    Returns:
        UTM zone number (9-12 for Western Canada)
    """
    utm_zone = int((lon + 180) / 6) + 1
    return max(9, min(12, utm_zone))


def is_in_western_canada(lon: float, lat: float) -> bool:
    """
    Check if coordinates are within Western Canada bounds.
    
    Args:
        lon: Longitude
        lat: Latitude
        
    Returns:
        True if within Western Canada bounds
    """
    lat_min, lat_max, lon_min, lon_max = RegionalBounds.WESTERN_CANADA
    return (lat_min <= lat <= lat_max) and (lon_min <= lon <= lon_max)
