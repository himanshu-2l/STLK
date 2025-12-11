"""
Weather Service for Sugarcane Maturity Prediction
Fetches weather data from OpenWeatherMap API and calculates GDD
"""

import os
import requests
from typing import Optional, Dict, List
from datetime import datetime, timedelta
import json

# OpenWeatherMap API configuration
OPENWEATHER_API_KEY = os.getenv('OPENWEATHER_API_KEY', '')
OPENWEATHER_BASE_URL = 'https://api.openweathermap.org/data/2.5'

# Cache for weather data (in-memory, simple implementation)
_weather_cache: Dict[str, Dict] = {}
_cache_expiry_hours = 6  # Cache expires after 6 hours


def get_weather_data(lat: float, lon: float, days_back: int = 30) -> Dict:
    """
    Get weather data for a location
    
    Args:
        lat: Latitude
        lon: Longitude
        days_back: Number of days to look back (max 5 for free API)
    
    Returns:
        Dictionary with weather data including temperature, rainfall, humidity
    """
    cache_key = f"{lat}_{lon}_{days_back}"
    
    # Check cache
    if cache_key in _weather_cache:
        cached_data = _weather_cache[cache_key]
        cache_time = cached_data.get('cache_time')
        if cache_time:
            hours_since_cache = (datetime.now() - cache_time).total_seconds() / 3600
            if hours_since_cache < _cache_expiry_hours:
                return cached_data.get('data', {})
    
    if not OPENWEATHER_API_KEY:
        # Return default values if API key not configured
        return _get_default_weather_data()
    
    try:
        # For historical data, we'll use current weather and forecast
        # Note: Free tier doesn't support historical data, so we'll use current + forecast
        current_url = f"{OPENWEATHER_BASE_URL}/weather"
        params = {
            'lat': lat,
            'lon': lon,
            'appid': OPENWEATHER_API_KEY,
            'units': 'metric'
        }
        
        response = requests.get(current_url, params=params, timeout=10)
        
        if response.status_code == 200:
            data = response.json()
            
            # Get forecast for next 5 days
            forecast_url = f"{OPENWEATHER_BASE_URL}/forecast"
            forecast_response = requests.get(forecast_url, params=params, timeout=10)
            forecast_data = forecast_response.json() if forecast_response.status_code == 200 else None
            
            weather_result = {
                'temperature': data['main']['temp'],
                'humidity': data['main']['humidity'],
                'rainfall_1h': data.get('rain', {}).get('1h', 0) if 'rain' in data else 0,
                'rainfall_3h': data.get('rain', {}).get('3h', 0) if 'rain' in data else 0,
                'wind_speed': data.get('wind', {}).get('speed', 0),
                'pressure': data.get('main', {}).get('pressure', 1013),
                'forecast': _process_forecast(forecast_data) if forecast_data else None
            }
            
            # Cache the result
            _weather_cache[cache_key] = {
                'data': weather_result,
                'cache_time': datetime.now()
            }
            
            return weather_result
        else:
            print(f"Weather API error: {response.status_code}")
            return _get_default_weather_data()
            
    except Exception as e:
        print(f"Error fetching weather data: {e}")
        return _get_default_weather_data()


def _process_forecast(forecast_data: Dict) -> List[Dict]:
    """Process forecast data to extract daily summaries"""
    if not forecast_data or 'list' not in forecast_data:
        return []
    
    daily_data = {}
    for item in forecast_data['list']:
        date_str = item['dt_txt'].split(' ')[0]  # Extract date
        if date_str not in daily_data:
            daily_data[date_str] = {
                'temps': [],
                'rainfall': 0,
                'humidity': []
            }
        
        daily_data[date_str]['temps'].append(item['main']['temp'])
        daily_data[date_str]['humidity'].append(item['main']['humidity'])
        if 'rain' in item:
            daily_data[date_str]['rainfall'] += item['rain'].get('3h', 0)
    
    # Calculate daily averages
    forecast_summary = []
    for date_str, data in daily_data.items():
        forecast_summary.append({
            'date': date_str,
            'avg_temp': sum(data['temps']) / len(data['temps']),
            'min_temp': min(data['temps']),
            'max_temp': max(data['temps']),
            'rainfall': data['rainfall'],
            'avg_humidity': sum(data['humidity']) / len(data['humidity'])
        })
    
    return forecast_summary


def calculate_gdd(temps: List[float], base_temp: float = 10.0) -> float:
    """
    Calculate Growing Degree Days (GDD)
    
    GDD = sum(max((Tmax + Tmin) / 2 - Tbase, 0)) for each day
    
    Args:
        temps: List of daily average temperatures
        base_temp: Base temperature (10°C for sugarcane)
    
    Returns:
        Total GDD
    """
    if not temps:
        return 0.0
    
    gdd_sum = 0.0
    for temp in temps:
        gdd = max((temp - base_temp), 0)
        gdd_sum += gdd
    
    return round(gdd_sum, 2)


def get_rainfall_summary(lat: float, lon: float, days: List[int] = [30, 60, 90]) -> Dict:
    """
    Get rainfall summary for specified periods
    
    Args:
        lat: Latitude
        lon: Longitude
        days: List of day periods to summarize (e.g., [30, 60, 90])
    
    Returns:
        Dictionary with rainfall for each period
    """
    weather_data = get_weather_data(lat, lon, max(days))
    
    # Since free API doesn't provide historical data, we'll estimate based on current conditions
    # In production, you'd use a paid API or historical weather database
    current_rainfall = weather_data.get('rainfall_1h', 0) + weather_data.get('rainfall_3h', 0)
    
    # Estimate historical rainfall (this is a simplified approach)
    # In real implementation, use historical weather API
    result = {}
    for period in days:
        # Estimate: assume average daily rainfall based on current conditions
        # This is a placeholder - replace with actual historical data
        estimated_daily_rainfall = max(0, current_rainfall * 0.5)  # Conservative estimate
        result[f'rainfall_{period}d'] = round(estimated_daily_rainfall * period, 2)
    
    return result


def get_temperature_summary(lat: float, lon: float, days: List[int] = [30]) -> Dict:
    """
    Get temperature summary for specified periods
    
    Args:
        lat: Latitude
        lon: Longitude
        days: List of day periods to summarize
    
    Returns:
        Dictionary with temperature statistics
    """
    weather_data = get_weather_data(lat, lon, max(days))
    
    current_temp = weather_data.get('temperature', 30.0)
    
    # Estimate historical temperatures (simplified)
    # In production, use historical weather API
    result = {}
    for period in days:
        # Estimate: assume temperature varies ±5°C from current
        # This is a placeholder - replace with actual historical data
        result[f'avg_temp_{period}d'] = round(current_temp, 1)
        result[f'min_temp_{period}d'] = round(current_temp - 5, 1)
        result[f'max_temp_{period}d'] = round(current_temp + 5, 1)
    
    return result


def get_gdd_for_location(lat: float, lon: float, days: int = 30) -> float:
    """
    Calculate GDD for a location over specified days
    
    Args:
        lat: Latitude
        lon: Longitude
        days: Number of days to calculate GDD for
    
    Returns:
        Total GDD
    """
    weather_data = get_weather_data(lat, lon, days)
    
    # Get forecast temperatures
    forecast = weather_data.get('forecast', [])
    if forecast:
        temps = [day['avg_temp'] for day in forecast]
        # Add current temperature
        temps.insert(0, weather_data.get('temperature', 30.0))
        # Extend with estimated temps if needed
        while len(temps) < days:
            temps.append(weather_data.get('temperature', 30.0))
        temps = temps[:days]
    else:
        # Use current temp as estimate
        current_temp = weather_data.get('temperature', 30.0)
        temps = [current_temp] * days
    
    return calculate_gdd(temps)


def _get_default_weather_data() -> Dict:
    """Return default weather data when API is unavailable"""
    return {
        'temperature': 30.0,
        'humidity': 65.0,
        'rainfall_1h': 0.0,
        'rainfall_3h': 0.0,
        'wind_speed': 5.0,
        'pressure': 1013.0,
        'forecast': None
    }


def get_wet_days(lat: float, lon: float, days: int = 30) -> int:
    """
    Estimate number of wet days (days with rainfall > 0.5mm)
    
    Args:
        lat: Latitude
        lon: Longitude
        days: Number of days to check
    
    Returns:
        Number of wet days
    """
    weather_data = get_weather_data(lat, lon, days)
    forecast = weather_data.get('forecast', [])
    
    if forecast:
        wet_days = sum(1 for day in forecast if day.get('rainfall', 0) > 0.5)
        # Add current day if raining
        if weather_data.get('rainfall_1h', 0) > 0.5 or weather_data.get('rainfall_3h', 0) > 0.5:
            wet_days += 1
        return min(wet_days, days)
    
    # Estimate: assume 20% of days are wet (typical for Indian monsoon)
    return int(days * 0.2)




