"""
Location Service for Sugarcane Maturity Prediction
Maps GPS coordinates to agro-climatic zones
"""

from typing import Optional, Dict, Tuple


# Agro-climatic zones mapping based on Indian states/regions
AGRO_CLIMATIC_ZONES = {
    # North West Zone
    'north_west': {
        'states': ['Punjab', 'Haryana', 'Rajasthan', 'Western Uttar Pradesh'],
        'lat_range': (28.0, 32.0),
        'lon_range': (73.0, 78.0),
        'characteristics': {
            'avg_temp': 32.0,
            'rainfall': 500,
            'maturity_adjustment': 0  # No adjustment
        }
    },
    # North Central Zone
    'north_central': {
        'states': ['Central Uttar Pradesh', 'Madhya Pradesh'],
        'lat_range': (23.0, 28.0),
        'lon_range': (75.0, 82.0),
        'characteristics': {
            'avg_temp': 30.0,
            'rainfall': 1000,
            'maturity_adjustment': -5  # Slightly earlier maturity
        }
    },
    # Peninsular Zone (Main sugarcane region)
    'peninsular': {
        'states': ['Maharashtra', 'Karnataka', 'Andhra Pradesh', 'Tamil Nadu'],
        'lat_range': (10.0, 20.0),
        'lon_range': (74.0, 83.0),
        'characteristics': {
            'avg_temp': 28.0,
            'rainfall': 1200,
            'maturity_adjustment': 0  # Standard maturity
        }
    },
    # East Coast Zone
    'east_coast': {
        'states': ['Odisha', 'West Bengal', 'Eastern Andhra Pradesh'],
        'lat_range': (15.0, 23.0),
        'lon_range': (80.0, 88.0),
        'characteristics': {
            'avg_temp': 29.0,
            'rainfall': 1500,
            'maturity_adjustment': -7  # Earlier maturity due to high rainfall
        }
    },
    # North East Zone
    'north_east': {
        'states': ['Assam', 'Bihar', 'Jharkhand'],
        'lat_range': (24.0, 28.0),
        'lon_range': (85.0, 95.0),
        'characteristics': {
            'avg_temp': 27.0,
            'rainfall': 2000,
            'maturity_adjustment': -10  # Much earlier maturity
        }
    },
    # Default zone
    'default': {
        'states': ['Other'],
        'lat_range': (0, 90),
        'lon_range': (0, 180),
        'characteristics': {
            'avg_temp': 30.0,
            'rainfall': 1000,
            'maturity_adjustment': 0
        }
    }
}


def get_agro_climatic_zone(lat: float, lon: float) -> str:
    """
    Map GPS coordinates to agro-climatic zone
    
    Args:
        lat: Latitude
        lon: Longitude
    
    Returns:
        Zone name (e.g., 'peninsular', 'north_west', etc.)
    """
    # Check each zone's lat/lon range
    for zone_name, zone_data in AGRO_CLIMATIC_ZONES.items():
        if zone_name == 'default':
            continue
        
        lat_range = zone_data['lat_range']
        lon_range = zone_data['lon_range']
        
        if (lat_range[0] <= lat <= lat_range[1] and 
            lon_range[0] <= lon <= lon_range[1]):
            return zone_name
    
    return 'default'


def get_zone_characteristics(lat: float, lon: float) -> Dict:
    """
    Get agro-climatic zone characteristics
    
    Args:
        lat: Latitude
        lon: Longitude
    
    Returns:
        Dictionary with zone characteristics
    """
    zone = get_agro_climatic_zone(lat, lon)
    return AGRO_CLIMATIC_ZONES[zone]['characteristics'].copy()


def get_state_from_coordinates(lat: float, lon: float) -> Optional[str]:
    """
    Estimate state from coordinates (simplified mapping)
    
    Args:
        lat: Latitude
        lon: Longitude
    
    Returns:
        Estimated state name or None
    """
    zone = get_agro_climatic_zone(lat, lon)
    
    # Return first state from zone's state list as estimate
    if zone != 'default':
        return AGRO_CLIMATIC_ZONES[zone]['states'][0]
    
    return None


def get_maturity_adjustment_days(lat: float, lon: float) -> int:
    """
    Get maturity adjustment in days based on agro-climatic zone
    
    Args:
        lat: Latitude
        lon: Longitude
    
    Returns:
        Adjustment in days (negative = earlier maturity, positive = later maturity)
    """
    characteristics = get_zone_characteristics(lat, lon)
    return characteristics.get('maturity_adjustment', 0)




