import PIL.Image
import numpy as np
import os

def analyze_image_layout(img_path):
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Input image not found at: {img_path}. Please make sure you run the script from the repository root.")

    print(f"Loading image: {img_path}")
    img = PIL.Image.open(img_path)
    arr = np.array(img)
    h, w, c = arr.shape
    print(f"Dimensions: {h} x {w} pixels\n")

    # 1. Target color calibration profiles
    target_colors = {
        "Purple (Infiltrating Tumor - IT)": [192, 42, 201],
        "Green (Cellular Tumor - CT)": [95, 204, 61],
        "Orange (Hyperplastic blood vessels - IThbv/CThbv)": [236, 113, 46]
    }

    # 2. Find Legend Boxes on the Left (x < 1000)
    print("--- 1. SCANNING LEGEND BOXES (LEFT SIDE) ---")
    for name, rgb in target_colors.items():
        r_val, g_val, b_val = rgb
        mask = (
            (np.abs(arr[:, :1000, 0].astype(int) - r_val) < 15) &
            (np.abs(arr[:, :1000, 1].astype(int) - g_val) < 15) &
            (np.abs(arr[:, :1000, 2].astype(int) - b_val) < 15)
        )
        y_coords, x_coords = np.where(mask)
        if len(y_coords) > 0:
            ymin, ymax = np.min(y_coords), np.max(y_coords)
            xmin, xmax = np.min(x_coords), np.max(x_coords)
            
            # Crop the detected legend area to find exact average RGB
            legend_crop = arr[ymin:ymax+1, xmin:xmax+1]
            mean_color = np.mean(legend_crop, axis=(0, 1))
            
            print(f"Found {name}:")
            print(f"  Pixel Y-range: {ymin} - {ymax}")
            print(f"  Pixel X-range: {xmin} - {xmax}")
            print(f"  Size: {ymax - ymin + 1}x{xmax - xmin + 1} pixels")
            print(f"  Average RGB color in crop: {mean_color.round(2)}\n")
        else:
            print(f"Did NOT find {name} on the left side of the image.\n")

    # 3. Find Annotation Map on the Right (x > 1000)
    print("--- 2. DETECTING ANNOTATION MAP BOUNDARIES (RIGHT SIDE) ---")
    combined_mask = np.zeros(arr.shape[:2], dtype=bool)
    for rgb in target_colors.values():
        r_val, g_val, b_val = rgb
        c_mask = (
            (np.abs(arr[:, :, 0].astype(int) - r_val) < 20) &
            (np.abs(arr[:, :, 1].astype(int) - g_val) < 20) &
            (np.abs(arr[:, :, 2].astype(int) - b_val) < 20)
        )
        combined_mask = combined_mask | c_mask

    # Restrict search area to the right half
    combined_mask[:, :1000] = False

    rows = np.any(combined_mask, axis=1)
    cols = np.any(combined_mask, axis=0)
    
    if np.any(rows) and np.any(cols):
        ymin, ymax = np.where(rows)[0][[0, -1]]
        xmin, xmax = np.where(cols)[0][[0, -1]]
        print("Detected Annotation Map Box:")
        print(f"  Y-range (rows): {ymin} to {ymax}")
        print(f"  X-range (cols): {xmin} to {xmax}")
        print(f"  Height: {ymax - ymin + 1} pixels")
        print(f"  Width:  {xmax - xmin + 1} pixels")
    else:
        print("Could not locate the annotation map on the right side.")

if __name__ == "__main__":
    img_path = "data/oneGBM.jpg"
    analyze_image_layout(img_path)
