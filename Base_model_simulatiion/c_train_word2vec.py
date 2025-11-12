import os
from androguard.misc import AnalyzeAPK, AnalyzeDex
from gensim.models import Word2Vec
import logging

# Reduce Androguard logging level
logging.getLogger("androguard").setLevel(logging.ERROR)


def get_methods(file_path):
    try:
        # First try as DEX file
        if file_path.endswith('.dex'):
            _, _, dx = AnalyzeDex(file_path)
            return [m.get_name() for m in dx.get_methods()]

        # Then try as APK file
        elif file_path.endswith('.apk'):
            a, d, dx = AnalyzeAPK(file_path)
            methods = []
            for dex in d:
                methods.extend([m.get_name() for m in dex.get_methods()])
            return methods

    except Exception as e:
        print(f"Error processing {os.path.basename(file_path)}: {str(e)}")
        return []


# Get the directory where this script is located (src folder)
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)

# Define paths
dex_dir = os.path.join(project_root, "dex")
model_path = os.path.join(project_root, "word2vec.model")

# Collect all methods
all_methods = []
for label in ["malware", "benign"]:
    label_dex_dir = os.path.join(dex_dir, label)
    print(f"Processing {label} files from {label_dex_dir}...")

    # Get both .dex and .apk files
    files = [f for f in os.listdir(label_dex_dir)
             if f.endswith('.dex') or f.endswith('.apk')]

    for file in files:
        file_path = os.path.join(label_dex_dir, file)
        methods = get_methods(file_path)
        if methods:
            all_methods.append(methods)
            print(f"Processed {file}, found {len(methods)} methods")
        else:
            print(f"No methods found in {file}")

# Train Word2Vec if we found any methods
if all_methods:
    print(f"\nTraining Word2Vec model on {len(all_methods)} files...")
    model = Word2Vec(
        sentences=all_methods,
        vector_size=224,
        window=5,
        min_count=1,
        workers=4,
        epochs=10
    )
    model.save(model_path)
    print(f"Model saved to {model_path}")
    print(f"Vocabulary size: {len(model.wv)}")

    if len(model.wv) > 0:
        print("\nSample methods in vocabulary:")
        print(list(model.wv.key_to_index.keys())[:5])
else:
    print("No methods found for training!")