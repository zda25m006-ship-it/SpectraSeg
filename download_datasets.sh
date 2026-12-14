#!/usr/bin/env bash
set -e
echo "=== Downloading all 5 Polyp Datasets from Kaggle into ./data/ ==="
echo "Note: If datasets are private, place ~/.kaggle/kaggle.json (chmod 600) or export KAGGLE_USERNAME and KAGGLE_KEY first."
mkdir -p ./data

python3 - << 'PYEOF'
import os
import kagglehub

datasets = {
    "kvasir":    "krishnaryali3/kvasir",
    "colondb":   "krishnaryali3/colondb",
    "clinicdb":  "krishnaryali3/clinicdb",
    "cvc300":    "krishnaryali3/cvc300",
    "bkai":      "krishnaryali3/bkai-ployp",
}

for local_name, slug in datasets.items():
    target = os.path.abspath(os.path.join("./data", local_name))
    if os.path.exists(target) and os.listdir(target):
        print(f"[SKIP] {local_name} already present at {target}")
        continue
    print(f"[DOWNLOAD] {slug} -> {target}")
    try:
        cache_path = kagglehub.dataset_download(slug)
        if os.path.islink(target):
            os.unlink(target)
        os.symlink(cache_path, target)
        print(f"  [OK] Linked {cache_path} -> {target}")
    except Exception as e:
        print(f"  [WARN] Could not download {slug}: {e}")
        if local_name == "colondb":
            try:
                cache_path = kagglehub.dataset_download("krishnaryali3/colondb-ployp")
                os.symlink(cache_path, target)
                print(f"  [OK] Fallback krishnaryali3/colondb-ployp linked -> {target}")
            except Exception as e2:
                print(f"  [ERR] Fallback also failed: {e2}")

print("\nDone! Check ./data/ contents:")
for d in sorted(os.listdir("./data")):
    print("  -", d)
PYEOF
