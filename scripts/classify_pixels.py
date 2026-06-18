import PIL.Image
import numpy as np
from scipy.ndimage import distance_transform_edt
import os

def run_classification():
    # 1. Define relative paths
    img_path = "data/oneGBM.jpg"
    npz_path = "data/annotated_matrix.npz"
    csv_path = "data/class_matrix.csv"

    # Verify input exists
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"Input image not found at: {img_path}. Please make sure you run the script from the repository root.")

    print(f"Loading image: {img_path}")
    img = PIL.Image.open(img_path)
    arr = np.array(img)

    # Crop coordinates of the annotation map on the right
    ymin, ymax = 324, 1453
    xmin, xmax = 1414, 2097
    crop = arr[ymin:ymax+1, xmin:xmax+1]

    h, w, c = crop.shape
    print(f"Cropped annotation map size: {h} x {w}")

    # 2. Define target colors
    purple_target = np.array([191, 42, 200])
    green_target = np.array([95, 204, 61])
    orange_target = np.array([236, 113, 46])

    # Calculate distances to each target color
    dist_purple = np.linalg.norm(crop - purple_target, axis=2)
    dist_green = np.linalg.norm(crop - green_target, axis=2)
    dist_orange = np.linalg.norm(crop - orange_target, axis=2)

    # Classification threshold (tolerance)
    threshold = 35

    # Initialize mask arrays
    is_purple = dist_purple < threshold
    is_green = dist_green < threshold
    is_orange = dist_orange < threshold

    # For pixels that might satisfy multiple thresholds, assign to the minimum distance
    min_dist = np.minimum(np.minimum(dist_purple, dist_green), dist_orange)
    is_purple = is_purple & (dist_purple == min_dist)
    is_green = is_green & (dist_green == min_dist)
    is_orange = is_orange & (dist_orange == min_dist)

    # 3. Disambiguate Orange pixels into IThbv and CThbv
    # We use distance transform to find the nearest non-orange, non-background pixel (either IT or CT)
    mask_it = is_purple
    mask_ct = is_green

    # Compute Euclidean distance transform from IT and CT masks
    dist_to_it = distance_transform_edt(~mask_it)
    dist_to_ct = distance_transform_edt(~mask_ct)

    # Classify orange pixels:
    # If closer to IT -> IThbv (Class 3)
    # If closer to CT -> CThbv (Class 4)
    is_ithbv = is_orange & (dist_to_it <= dist_to_ct)
    is_cthbv = is_orange & (dist_to_it > dist_to_ct)

    # 4. Create final classification matrix
    # 0: Background / Unannotated
    # 1: Infiltrating Tumor (IT)
    # 2: Cellular Tumor (CT)
    # 3: Hyperplastic blood vessels in infiltrating tumor (IThbv)
    # 4: Hyperplastic blood vessels in cellular tumor (CThbv)
    class_matrix = np.zeros((h, w), dtype=np.uint8)
    class_matrix[is_purple] = 1
    class_matrix[is_green] = 2
    class_matrix[is_ithbv] = 3
    class_matrix[is_cthbv] = 4

    # 5. Get class distribution
    unique_classes, counts = np.unique(class_matrix, return_counts=True)
    class_names = {
        0: "Background / Unannotated",
        1: "Infiltrating Tumor (IT)",
        2: "Cellular Tumor (CT)",
        3: "Hyperplastic blood vessels in infiltrating tumor (IThbv)",
        4: "Hyperplastic blood vessels in cellular tumor (CThbv)"
    }

    print("\nClass distribution:")
    for cls, cnt in zip(unique_classes, counts):
        name = class_names.get(cls, "Unknown")
        pct = (cnt / (h * w)) * 100
        print(f"Class {cls} ({name}): {cnt} pixels ({pct:.2f}%)")

    # 6. Save outputs
    # Save as compressed .npz file
    np.savez_compressed(
        npz_path,
        rgb_matrix=crop,
        class_matrix=class_matrix,
        class_names=np.array(list(class_names.values())),
        crop_coords=np.array([ymin, ymax, xmin, xmax])
    )
    print(f"Saved NumPy compressed file to: {npz_path}")

    # Save as CSV file
    np.savetxt(csv_path, class_matrix, fmt='%d', delimiter=',')
    print(f"Saved CSV matrix to: {csv_path}")

if __name__ == "__main__":
    run_classification()
