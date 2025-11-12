import os
from sklearn.model_selection import train_test_split

# Get the base directory of your project (assuming this script is in src/)
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)  # Goes up one level to Thesis/

# Split graphs
train_graphs, test_graphs = train_test_split(graphs, test_size=0.2, random_state=42)
train_graphs, val_graphs = train_test_split(train_graphs, test_size=0.25, random_state=42)

# Corrected path handling
def get_image_path(dex_name):
    label = "malware" if "malware" in dex_name else "benign"
    return os.path.join(project_root, "images", label, f"{dex_name}.png")  # Fixed path

# Build datasets
train_data = [(get_image_path(g.dex_name), g) for g in train_graphs 
              if os.path.exists(get_image_path(g.dex_name))]
val_data = [(get_image_path(g.dex_name), g) for g in val_graphs 
            if os.path.exists(get_image_path(g.dex_name))]
test_data = [(get_image_path(g.dex_name), g) for g in test_graphs 
             if os.path.exists(get_image_path(g.dex_name))]

print(f"Train samples: {len(train_data)}, Val samples: {len(val_data)}, Test samples: {len(test_data)}")