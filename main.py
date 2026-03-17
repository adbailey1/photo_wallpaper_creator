import cv2
import numpy as np
import argparse

def create_full_bleed_wallpaper(image_path, target_width=1080, target_height=1920, blur_kernel=(99, 99)):
    """
    Extends an image to a new aspect ratio using a blurred version as padding.
    The original image is scaled to fill the canvas width, prioritizing the 
    central content (like text).

    :param image_path: Path to the original image file.
    :param target_width: Desired final width (e.g., 1080).
    :param target_height: Desired final height (e.g., 1920).
    :param blur_kernel: The size of the Gaussian blur kernel (e.g., (99, 99)).
    :return: The final processed image as a NumPy array.
    """
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Image not found at {image_path}")

    h, w = img.shape[:2]

    # --- Step A: Determine Scaling for the Blurred Background ---
    # The background must be scaled to FILL the entire target canvas (covering both dimensions).
    bg_scale_factor = max(target_width / w, target_height / h)
    
    bg_w = int(w * bg_scale_factor)
    bg_h = int(h * bg_scale_factor)
    
    # Bilinear interpolation for smooth stretching
    background_img = cv2.resize(img, (bg_w, bg_h), interpolation=cv2.INTER_LINEAR)

    # Center crop the scaled background to match the final canvas size
    bg_x_offset = (bg_w - target_width) // 2
    bg_y_offset = (bg_h - target_height) // 2
    
    final_canvas = background_img[
        bg_y_offset : bg_y_offset + target_height, 
        bg_x_offset : bg_x_offset + target_width
    ]
    
    # Apply Gaussian Blur to the background
    final_canvas = cv2.GaussianBlur(final_canvas, blur_kernel, 0)

    # --- Step B: Calculate Scaling for the Centered Original Image ---
    # Goal: Scale the original image down until its WIDEST dimension fits the target canvas
    center_scale_factor = min(target_width / w, target_height / h)
    
    center_w = int(w * center_scale_factor)
    center_h = int(h * center_scale_factor)

    x_offset = (target_width - center_w) // 2
    y_offset = (target_height - center_h) // 2
    
    # --- Step C: Overlay the Original Image ---
    original_resized = cv2.resize(img, (center_w, center_h), interpolation=cv2.INTER_LINEAR)

    final_canvas[
        y_offset : y_offset + center_h, 
        x_offset : x_offset + center_w
    ] = original_resized

    return final_canvas

# --- COMMAND LINE INTERFACE --- 
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Create a full-bleed blurred wallpaper from an image.")
    
    # Define the two required arguments
    parser.add_argument("input_image", help="Path to the original image file (e.g., input.png)")
    parser.add_argument("save_path", help="Path where the final image will be saved (e.g., output.png)")
    
    # Optional arguments for width and height (defaults to iPhone 17 Pro resolution)
    parser.add_argument("--width", type=int, default=1206, help="Target width (default: 1206)")
    parser.add_argument("--height", type=int, default=2622, help="Target height (default: 2622)")

    args = parser.parse_args()

    try:
        final_image = create_full_bleed_wallpaper(
            args.input_image, 
            target_width=args.width, 
            target_height=args.height
        )
        
        cv2.imwrite(args.save_path, final_image)
        print(f"\n✅ Successfully saved extended image to: {args.save_path}")

    except FileNotFoundError as e:
        print(f"\n❌ Error: {e}")
        print("Please ensure the input image path is correct.")
    except Exception as e:
        print(f"\n❌ An unexpected error occurred: {e}")