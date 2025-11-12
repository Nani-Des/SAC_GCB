# Colab Guide (GPU/CPU)

> Works with default Colab runtimes. Adjust Torch/PyG wheels if Colab updates versions.

## 1) Setup
```python
!pip -q install androguard==3.4.0.dev2 networkx==3.2.1 tqdm==4.66.4 scikit-learn==1.4.2
import torch, re, sys, subprocess, os, urllib.parse

# 1a) Install PyTorch (GPU if available)
if torch.cuda.is_available():
    !pip -q install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    torch_version = torch.__version__.split('+')[0]
    cu_tag = 'cu121'
else:
    !pip -q install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    torch_version = torch.__version__.split('+')[0]
    cu_tag = 'cpu'

# 1b) Install PyG wheels matching Torch/CUDA
whl_base = f'https://data.pyg.org/whl/torch-{torch_version}+{cu_tag}.html'
print('Installing PyG from:', whl_base)
!pip -q install pyg-lib torch-scatter torch-sparse torch-cluster torch-spline-conv torch-geometric -f $whl_base
```

## 2) Bring code & data in
- Upload the zip you downloaded (`sac_gcb_repro.zip`) and unzip:
```python
from google.colab import files
uploaded = files.upload()  # select SAC_GCB.zip
!unzip -o sac_gcb_repro.zip -d sac_gcb_repro
%cd sac_gcb_repro
```

- Create the expected dataset folders and upload a few APKs for a smoke test:
```
datasets/
  benign/   (put some benign APKs here)
  malware/  (put some malware APKs here)
```

## 3) Run the pipeline
```python
!python tools/preprocess.py --in datasets --out artifacts/preprocessed --workers 2
!python tools/build_graphs.py --in artifacts/preprocessed --out artifacts/graphs --cosine_thresh 0.85 --topk 20
!python train.py --graphs artifacts/graphs --folds 5 --epochs 10 --batch 4 --lr 1e-3
```

Check `runs/` for metrics and fold-wise results.
