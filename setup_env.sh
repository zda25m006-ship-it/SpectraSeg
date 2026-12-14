#!/usr/bin/env bash
set -e
echo "=== [1/3] Installing Python dependencies ==="
pip install --upgrade pip
pip install -r requirements.txt

echo "=== [2/3] Cloning HealthX-Lab/MedCLIPSeg (for official SurfaceDice NSD) ==="
if [ ! -d "./MedCLIPSeg" ]; then
    git clone --depth 1 https://github.com/HealthX-Lab/MedCLIPSeg ./MedCLIPSeg
else
    echo "MedCLIPSeg already exists, skipping clone."
fi

echo "=== [3/3] Checking GPU ==="
python3 -c "import torch; print('PyTorch:', torch.__version__, '| CUDA available:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
echo "Setup complete! Next run: bash download_datasets.sh"
