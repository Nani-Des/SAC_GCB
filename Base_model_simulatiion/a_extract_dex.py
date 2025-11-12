import os
from androguard.misc import AnalyzeAPK


def extract_dex(apk_path, output_dir):
    try:
        a, d, dx = AnalyzeAPK(apk_path)
        for i, dex in enumerate(d):
            output_path = os.path.join(output_dir, f"{os.path.basename(apk_path)}_{i}.dex")
            with open(output_path, "wb") as f:
                f.write(dex.get_raw())
    except Exception as e:
        print(f"Skipping {apk_path}: {str(e)}")


# Get the directory where this script is located (src folder)
script_dir = os.path.dirname(os.path.abspath(__file__))
# Go up one level to the Thesis project root
project_root = os.path.dirname(script_dir)

# Define paths relative to project root
datasets_dir = os.path.join(project_root, "Datasets")
dex_dir = os.path.join(project_root, "dex")

# Process all APKs
for label in ["malware", "benign"]:
    label_dex_dir = os.path.join(dex_dir, label)
    os.makedirs(label_dex_dir, exist_ok=True)

    label_apk_dir = os.path.join(datasets_dir, label)
    for apk in os.listdir(label_apk_dir):
        apk_path = os.path.join(label_apk_dir, apk)
        extract_dex(apk_path, label_dex_dir)

print("DEX extraction completed!")