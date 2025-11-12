import os
import cv2
import numpy as np


def dex_to_image(dex_path, img_size=224):
    with open(dex_path, "rb") as f:
        bytecode = np.frombuffer(f.read(), dtype=np.uint8)
    # Ensure bytecode is exactly img_size*img_size length
    bytecode = bytecode[:img_size * img_size]
    bytecode = np.pad(bytecode, (0, max(0, img_size * img_size - len(bytecode))),
                      mode='constant')
    img = bytecode.reshape((img_size, img_size))
    # Apply contrast enhancement
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(img)


# Get the directory where this script is located (src folder)
script_dir = os.path.dirname(os.path.abspath(__file__))
# Go up one level to the Thesis project root
project_root = os.path.dirname(script_dir)

# Define paths relative to project root
dex_dir = os.path.join(project_root, "dex")
images_dir = os.path.join(project_root, "images")

# Process all DEX files
for label in ["malware", "benign"]:
    # Create output directory
    label_images_dir = os.path.join(images_dir, label)
    os.makedirs(label_images_dir, exist_ok=True)

    # Process each DEX file
    label_dex_dir = os.path.join(dex_dir, label)
    for dex_file in os.listdir(label_dex_dir):
        dex_path = os.path.join(label_dex_dir, dex_file)
        try:
            img = dex_to_image(dex_path)
            output_path = os.path.join(label_images_dir, f"{os.path.splitext(dex_file)[0]}.png")
            cv2.imwrite(output_path, img)
        except Exception as e:
            print(f"Skipping {dex_file}: {str(e)}")

print("DEX to image conversion completed!")