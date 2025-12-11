"""
Image Processing Utilities for Stalk Color Detection
"""

import numpy as np
from PIL import Image
import io
import base64

def analyze_stalk_color(image_bytes: bytes) -> dict:
    """
    Analyze stalk color from image
    
    Returns:
        dict with stalk_color_score (0.0-1.0) and stalk_color_category
    """
    try:
        # Load image
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize for faster processing (optional)
        image.thumbnail((800, 800), Image.Resampling.LANCZOS)
        
        # Convert to numpy array
        img_array = np.array(image)
        
        # Extract center region (where stalk is likely to be)
        h, w = img_array.shape[:2]
        center_h_start = h // 4
        center_h_end = 3 * h // 4
        center_w_start = w // 4
        center_w_end = 3 * w // 4
        
        center_region = img_array[center_h_start:center_h_end, center_w_start:center_w_end]
        
        # Calculate average RGB values
        avg_r = np.mean(center_region[:, :, 0])
        avg_g = np.mean(center_region[:, :, 1])
        avg_b = np.mean(center_region[:, :, 2])
        
        # Calculate color score based on RGB values
        # Green stalks: high G, low R, low B
        # Yellow stalks: high R, high G, low B
        # Brown stalks: moderate R, low G, low B
        
        # Method 1: Greenness index (higher = greener)
        greenness = avg_g / (avg_r + avg_g + avg_b + 1e-6)
        
        # Method 2: Yellow-brown index
        # Yellow: R and G are high, B is low
        # Brown: R is moderate, G and B are low
        yellow_index = (avg_r + avg_g) / (avg_r + avg_g + avg_b + 1e-6)
        brown_index = avg_r / (avg_r + avg_g + avg_b + 1e-6) * (1 - greenness)
        
        # Calculate stalk color score (0.0 = green, 1.0 = brown)
        # Higher greenness = lower score (more green)
        # Higher yellow/brown index = higher score (more mature)
        
        # Normalize to 0-1 range
        # Green stalks: greenness > 0.4, score < 0.3
        # Yellow stalks: greenness 0.3-0.4, score 0.3-0.7
        # Brown stalks: greenness < 0.3, score > 0.7
        
        if greenness > 0.4:
            # Green stalk
            stalk_color_score = (0.4 - greenness) * 0.75  # Maps to 0.0-0.3
            stalk_color_score = max(0.0, min(0.3, stalk_color_score))
            category = 'green'
        elif greenness > 0.3:
            # Yellow-green to yellow
            stalk_color_score = 0.3 + (0.4 - greenness) * 4  # Maps to 0.3-0.7
            stalk_color_score = max(0.3, min(0.7, stalk_color_score))
            if stalk_color_score < 0.5:
                category = 'yellow_green'
            else:
                category = 'yellow'
        else:
            # Brown-yellow to brown
            stalk_color_score = 0.7 + (0.3 - greenness) * 1.0  # Maps to 0.7-1.0
            stalk_color_score = max(0.7, min(1.0, stalk_color_score))
            if stalk_color_score < 0.85:
                category = 'brown_yellow'
            else:
                category = 'brown'
        
        # Alternative: Use HSV color space for better color analysis
        from colorsys import rgb_to_hsv
        hsv_r = rgb_to_hsv(avg_r/255, avg_g/255, avg_b/255)
        hue = hsv_r[0]  # 0-1, where 0=red, 0.33=green, 0.17=yellow
        
        # Refine score based on hue
        if 0.1 < hue < 0.25:  # Yellow range
            if stalk_color_score < 0.5:
                stalk_color_score = 0.5
        elif hue < 0.1 or hue > 0.9:  # Red/Brown range
            if stalk_color_score < 0.7:
                stalk_color_score = 0.7
        
        return {
            'stalk_color_score': round(float(stalk_color_score), 3),
            'stalk_color_category': category,
            'rgb_values': {
                'r': int(avg_r),
                'g': int(avg_g),
                'b': int(avg_b)
            },
            'greenness': round(float(greenness), 3),
            'hue': round(float(hue), 3)
        }
        
    except Exception as e:
        # Fallback: return default values
        return {
            'stalk_color_score': 0.5,
            'stalk_color_category': 'yellow',
            'rgb_values': {'r': 200, 'g': 200, 'b': 100},
            'greenness': 0.4,
            'hue': 0.17,
            'error': str(e)
        }

def process_image_base64(image_base64: str) -> dict:
    """Process base64 encoded image"""
    try:
        # Decode base64
        image_bytes = base64.b64decode(image_base64)
        return analyze_stalk_color(image_bytes)
    except Exception as e:
        return {
            'stalk_color_score': 0.5,
            'stalk_color_category': 'yellow',
            'error': str(e)
        }

def analyze_canopy_photo(image_bytes: bytes) -> dict:
    """
    Analyze canopy photo to extract green vs yellow ratio, leaf dryness, and canopy density
    
    Returns:
        dict with canopy_green_ratio, canopy_yellow_ratio, canopy_density, leaf_dryness_percent
    """
    try:
        # Load image
        image = Image.open(io.BytesIO(image_bytes))
        
        # Convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Resize for faster processing
        image.thumbnail((800, 800), Image.Resampling.LANCZOS)
        
        # Convert to numpy array
        img_array = np.array(image)
        
        # Calculate RGB values for entire image (canopy)
        h, w = img_array.shape[:2]
        total_pixels = h * w
        
        # Calculate average RGB
        avg_r = np.mean(img_array[:, :, 0])
        avg_g = np.mean(img_array[:, :, 1])
        avg_b = np.mean(img_array[:, :, 2])
        
        # Calculate green vs yellow ratio
        # Green pixels: high G, moderate R, low B
        # Yellow pixels: high R and G, low B
        # Brown/dry pixels: moderate R, low G, low B
        
        # Green ratio: pixels where G > R and G > B
        green_mask = (img_array[:, :, 1] > img_array[:, :, 0]) & (img_array[:, :, 1] > img_array[:, :, 2])
        green_pixels = np.sum(green_mask)
        canopy_green_ratio = green_pixels / total_pixels
        
        # Yellow ratio: pixels where R and G are high, B is low
        yellow_mask = (img_array[:, :, 0] > 150) & (img_array[:, :, 1] > 150) & (img_array[:, :, 2] < 100)
        yellow_pixels = np.sum(yellow_mask)
        canopy_yellow_ratio = yellow_pixels / total_pixels
        
        # Brown/dry ratio: pixels where R is moderate, G and B are low
        brown_mask = (img_array[:, :, 0] > 100) & (img_array[:, :, 0] < 180) & (img_array[:, :, 1] < 100) & (img_array[:, :, 2] < 100)
        brown_pixels = np.sum(brown_mask)
        canopy_brown_ratio = brown_pixels / total_pixels
        
        # Calculate canopy density (based on overall brightness and contrast)
        # Dense canopy: darker overall, higher contrast
        # Sparse canopy: brighter overall, lower contrast
        brightness = np.mean(img_array) / 255.0
        contrast = np.std(img_array) / 255.0
        
        # Density score: lower brightness + higher contrast = denser canopy
        canopy_density = (1 - brightness) * contrast
        canopy_density = max(0.0, min(1.0, canopy_density))
        
        # Estimate leaf dryness percentage
        # Dry leaves: higher brown ratio, lower green ratio
        # Formula: dryness = brown_ratio * 100 + (1 - green_ratio) * 50
        leaf_dryness_percent = min(100.0, max(0.0, (canopy_brown_ratio * 100) + ((1 - canopy_green_ratio) * 30)))
        
        # Calculate HSV for overall color analysis
        from colorsys import rgb_to_hsv
        hsv = rgb_to_hsv(avg_r/255, avg_g/255, avg_b/255)
        
        return {
            'canopy_green_ratio': round(float(canopy_green_ratio), 3),
            'canopy_yellow_ratio': round(float(canopy_yellow_ratio), 3),
            'canopy_brown_ratio': round(float(canopy_brown_ratio), 3),
            'canopy_density': round(float(canopy_density), 3),
            'leaf_dryness_percent': round(float(leaf_dryness_percent), 1),
            'brightness': round(float(brightness), 3),
            'contrast': round(float(contrast), 3),
            'hsv': {
                'h': round(float(hsv[0]), 3),
                's': round(float(hsv[1]), 3),
                'v': round(float(hsv[2]), 3)
            }
        }
        
    except Exception as e:
        # Fallback: return default values
        return {
            'canopy_green_ratio': 0.5,
            'canopy_yellow_ratio': 0.3,
            'canopy_brown_ratio': 0.2,
            'canopy_density': 0.5,
            'leaf_dryness_percent': 30.0,
            'error': str(e)
        }




