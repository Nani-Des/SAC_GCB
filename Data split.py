import os
import random
import tkinter as tk
from tkinter import filedialog

TOTAL_SAMPLES = 22024  # fixed number of total samples to use

def load_hashes(file_path, label):
    """Load hashes from a file and assign a label."""
    with open(file_path, 'r') as f:
        hashes = [line.strip() for line in f if line.strip()]
    return [(h, label) for h in hashes]

def save_split(base_dir, fold_num, split_name, data):
    """Save hashes (with labels) for each split in its fold directory."""
    fold_dir = os.path.join(base_dir, f"fold_{fold_num}")
    os.makedirs(fold_dir, exist_ok=True)
    file_path = os.path.join(fold_dir, f"{split_name}.txt")
    with open(file_path, "w") as f:
        for h, label in data:
            f.write(f"{h},{label}\n")

def create_five_folds(all_data, num_folds=5):
    """Generate 5 folds for cross-validation."""
    random.shuffle(all_data)
    fold_size = len(all_data) // num_folds
    folds = [all_data[i * fold_size:(i + 1) * fold_size] for i in range(num_folds)]

    # Add leftover samples evenly across folds
    leftovers = all_data[num_folds * fold_size:]
    for i, item in enumerate(leftovers):
        folds[i % num_folds].append(item)

    return folds

def split_data(base_dir, folds):
    """Perform 5-fold cross-validation splits (60/20/20 per fold)."""
    for i in range(len(folds)):
        test = folds[i]
        val = folds[(i + 1) % len(folds)]
        train = [sample for j, fold in enumerate(folds) if j not in [i, (i + 1) % len(folds)] for sample in fold]

        save_split(base_dir, i + 1, "train", train)
        save_split(base_dir, i + 1, "validation", val)
        save_split(base_dir, i + 1, "test", test)

        print(f"✅ Fold {i + 1}: Train={len(train)}, Val={len(val)}, Test={len(test)}")

def main():
    random.seed(42)

    root = tk.Tk()
    root.withdraw()

    print("📁 Please select your hash files...")

    goodware_path = filedialog.askopenfilename(
        title="Select goodware_hashes.txt",
        filetypes=[("Text Files", "*.txt")]
    )
    if not goodware_path:
        print("❌ No goodware file selected.")
        return

    malware_path = filedialog.askopenfilename(
        title="Select malware_hashes.txt",
        filetypes=[("Text Files", "*.txt")]
    )
    if not malware_path:
        print("❌ No malware file selected.")
        return

    # Load data
    goodware_data = load_hashes(goodware_path, "goodware")
    malware_data = load_hashes(malware_path, "malware")

    all_data = goodware_data + malware_data
    random.shuffle(all_data)

    # Limit to exactly TOTAL_SAMPLES
    if len(all_data) > TOTAL_SAMPLES:
        all_data = all_data[:TOTAL_SAMPLES]

    print(f"\n📊 Total samples used: {len(all_data)} (of {len(goodware_data) + len(malware_data)})")
    print(f"   Goodware: {len(goodware_data)}")
    print(f"   Malware:  {len(malware_data)}")

    # Create output directory
    base_dir = "output_folds"
    os.makedirs(base_dir, exist_ok=True)

    # Create folds and perform 60/20/20 split for each
    folds = create_five_folds(all_data, num_folds=5)
    split_data(base_dir, folds)

    print("\n✅ Done! All folds saved in 'output_folds/' directory.")
    print("Each fold contains:")
    print("  - train.txt")
    print("  - validation.txt")
    print("  - test.txt")

if __name__ == "__main__":
    main()
