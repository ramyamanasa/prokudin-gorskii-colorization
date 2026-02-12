import numpy as np
from skimage import io, transform
import imageio
import os

def load_image(filepath):
    # Read image and normalize to [0,1] range based on data type
    img = io.imread(filepath)
    if img.dtype == np.uint8:
        img = img.astype(np.float64) / 255.0
    elif img.dtype == np.uint16:
        img = img.astype(np.float64) / 65535.0
    else:
        img = img.astype(np.float64)
    return img

def split_channels(img):
    # Split image into three equal vertical sections (B, G, R from top to bottom)
    height = img.shape[0]
    third = height // 3
    b = img[:third, :]
    g = img[third:2*third, :]
    r = img[2*third:3*third, :]
    
    # Ensure all channels have the same dimensions
    min_h = min(b.shape[0], g.shape[0], r.shape[0])
    min_w = min(b.shape[1], g.shape[1], r.shape[1])
    b = b[:min_h, :min_w]
    g = g[:min_h, :min_w]
    r = r[:min_h, :min_w]
    
    return b, g, r

def crop_borders(img, border_percent=0.05):
    # Crop borders by given percentage to avoid edge artifacts
    h, w = img.shape[:2]
    crop_h = int(h * border_percent)
    crop_w = int(w * border_percent)
    if len(img.shape) == 2:
        return img[crop_h:h-crop_h, crop_w:w-crop_w]
    else:
        return img[crop_h:h-crop_h, crop_w:w-crop_w, :]

def align_metric_ncc(img1, img2):
    # Compute normalized cross-correlation
    img1_flat = img1.flatten()
    img2_flat = img2.flatten()
    img1_norm = img1_flat - np.mean(img1_flat)
    img2_norm = img2_flat - np.mean(img2_flat)
    numerator = np.dot(img1_norm, img2_norm)
    denominator = np.linalg.norm(img1_norm) * np.linalg.norm(img2_norm)
    if denominator == 0:
        return 0
    return numerator / denominator

def align_metric_l2(img1, img2):
    # Compute mean squared error (negative for maximization)
    return -np.mean((img1 - img2) ** 2)

def shift_image(img, dx, dy):
    # Shift image by (dx, dy) pixels using circular shift
    shifted = np.roll(img, dy, axis=0)
    shifted = np.roll(shifted, dx, axis=1)
    return shifted

def align_single_scale(ref, target, search_range=15, metric='ncc'):
    # Align target to reference using exhaustive search over displacement window
    ref_cropped = crop_borders(ref, 0.15)
    target_cropped = crop_borders(target, 0.15)
    best_score = -np.inf
    best_dx, best_dy = 0, 0
    
    # Search over all possible displacements
    for dy in range(-search_range, search_range + 1):
        for dx in range(-search_range, search_range + 1):
            shifted = shift_image(target_cropped, dx, dy)
            
            # Compare overlapping regions only
            h_min = min(ref_cropped.shape[0], shifted.shape[0])
            w_min = min(ref_cropped.shape[1], shifted.shape[1])
            ref_compare = ref_cropped[:h_min, :w_min]
            shifted_compare = shifted[:h_min, :w_min]
            
            # Compute alignment score
            if metric == 'ncc':
                score = align_metric_ncc(ref_compare, shifted_compare)
            else:
                score = align_metric_l2(ref_compare, shifted_compare)
            
            if score > best_score:
                best_score = score
                best_dx, best_dy = dx, dy
    
    aligned = shift_image(target, best_dx, best_dy)
    return best_dx, best_dy, aligned

def downsample_image(img, factor=2):
    # Downsample image by given factor
    h, w = img.shape
    new_h, new_w = h // factor, w // factor
    downsampled = transform.resize(img, (new_h, new_w), anti_aliasing=True, preserve_range=True)
    return downsampled

def build_pyramid(img, max_levels=None):
    # Build image pyramid by recursively downsampling
    pyramid = [img]
    current = img
    if max_levels is None:
        min_dim = min(img.shape[0], img.shape[1])
        max_levels = int(np.log2(min_dim / 50))
    
    for level in range(max_levels):
        if min(current.shape[0], current.shape[1]) < 50:
            break
        current = downsample_image(current, factor=2)
        pyramid.append(current)
    
    return pyramid[::-1]  # Return coarse to fine

def align_pyramid(ref, target, metric='ncc'):
    # Align using coarse-to-fine pyramid approach
    ref_pyramid = build_pyramid(ref)
    target_pyramid = build_pyramid(target)
    dx, dy = 0, 0
    
    # Process from coarsest to finest level
    for level, (ref_level, target_level) in enumerate(zip(ref_pyramid, target_pyramid)):
        if level > 0:
            # Scale up displacement from previous level
            dx *= 2
            dy *= 2
        shifted_target = shift_image(target_level, dx, dy)
        # Use larger search at coarse level, smaller at fine levels
        search_range = 5 if level > 0 else 20
        delta_dx, delta_dy, _ = align_single_scale(ref_level, shifted_target, search_range=search_range, metric=metric)
        dx += delta_dx
        dy += delta_dy
    
    aligned = shift_image(target, dx, dy)
    return dx, dy, aligned

def process_image(filepath, output_dir, use_pyramid=True, metric='ncc'):
    # Process a single image: align channels and save result
    print(f"Processing {os.path.basename(filepath)}...")
    
    img = load_image(filepath)
    b, g, r = split_channels(img)
    
    # Align green and red to blue reference
    if use_pyramid:
        g_dx, g_dy, g_aligned = align_pyramid(b, g, metric=metric)
        r_dx, r_dy, r_aligned = align_pyramid(b, r, metric=metric)
    else:
        g_dx, g_dy, g_aligned = align_single_scale(b, g, search_range=20, metric=metric)
        r_dx, r_dy, r_aligned = align_single_scale(b, r, search_range=20, metric=metric)
    
    # Ensure all channels have same dimensions
    min_h = min(b.shape[0], g_aligned.shape[0], r_aligned.shape[0])
    min_w = min(b.shape[1], g_aligned.shape[1], r_aligned.shape[1])
    b = b[:min_h, :min_w]
    g_aligned = g_aligned[:min_h, :min_w]
    r_aligned = r_aligned[:min_h, :min_w]
    
    print(f"  G: ({g_dx}, {g_dy})  R: ({r_dx}, {r_dy})")
    
    # Stack channels into RGB image and crop final borders
    color_img = np.dstack([r_aligned, g_aligned, b])
    color_img = np.clip(color_img, 0, 1)
    color_img = crop_borders(color_img, 0.08)
    
    # Save as JPG
    basename = os.path.splitext(os.path.basename(filepath))[0]
    output_path = os.path.join(output_dir, f"{basename}_aligned.jpg")
    output_img = (color_img * 255).astype(np.uint8)
    imageio.imwrite(output_path, output_img)
    
    return {
        'filename': os.path.basename(filepath),
        'g_offset': (g_dx, g_dy),
        'r_offset': (r_dx, r_dy),
        'output': output_path
    }

def main():
    data_dir = "coms4732_hw1_data"
    external_dir = "external_data"
    
    single_scale_dir = "outputs/single_scale"
    pyramid_dir = "outputs/pyramid"
    custom_dir = "outputs/custom"
    
    os.makedirs(single_scale_dir, exist_ok=True)
    os.makedirs(pyramid_dir, exist_ok=True)
    os.makedirs(custom_dir, exist_ok=True)
    
    results = {'single_scale': [], 'pyramid': [], 'custom': []}
    
    # Process JPG images with single-scale alignment
    print("\n[Single-scale - JPG]")
    jpg_files = ['cathedral.jpg', 'monastery.jpg', 'tobolsk.jpg']
    for filename in jpg_files:
        filepath = os.path.join(data_dir, filename)
        if os.path.exists(filepath):
            result = process_image(filepath, single_scale_dir, use_pyramid=False, metric='l2')
            results['single_scale'].append(result)
    
    # Process TIF images with pyramid alignment
    print("\n[Pyramid - TIF]")
    if os.path.exists(data_dir):
        tif_files = [f for f in os.listdir(data_dir) if f.endswith('.tif')]
        for filename in sorted(tif_files):
            filepath = os.path.join(data_dir, filename)
            result = process_image(filepath, pyramid_dir, use_pyramid=True, metric='l2')
            results['pyramid'].append(result)
    
    # Process custom images
    print("\n[Custom images]")
    if os.path.exists(external_dir):
        custom_files = [f for f in os.listdir(external_dir) if f.endswith('.tif')]
        for filename in sorted(custom_files):
            filepath = os.path.join(external_dir, filename)
            result = process_image(filepath, custom_dir, use_pyramid=True, metric='l2')
            results['custom'].append(result)
    
    print(f"\nDone. {len(results['single_scale']) + len(results['pyramid']) + len(results['custom'])} images processed.")
    
    # Write offsets to file
    with open('outputs/offsets.txt', 'w') as f:
        f.write("Single-scale (L2/MSE):\n")
        for r in results['single_scale']:
            f.write(f"  {r['filename']}: G{r['g_offset']}, R{r['r_offset']}\n")
        f.write("\nPyramid (L2/MSE):\n")
        for r in results['pyramid']:
            f.write(f"  {r['filename']}: G{r['g_offset']}, R{r['r_offset']}\n")
        f.write("\nCustom:\n")
        for r in results['custom']:
            f.write(f"  {r['filename']}: G{r['g_offset']}, R{r['r_offset']}\n")

if __name__ == "__main__":
    main()