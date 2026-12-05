"""python check_gpu.py  -> tells you whether PyTorch can use your NVIDIA GPU."""
import torch, timm, sys
print('Python', sys.version.split()[0], '| torch', torch.__version__, '| timm', timm.__version__)
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f'GPU OK: {p.name}, {p.total_memory / 1024**3:.1f} GB')
    x = torch.randn(512, 512, device='cuda'); print('test on GPU:', float((x @ x).sum()) is not None)
else:
    print('NO GPU visible to PyTorch.')
    if '+cpu' in torch.__version__ or torch.version.cuda is None:
        print('Your torch is the CPU-only build. Install the CUDA build (see README_v4.md, step 2).')
    else:
        print('torch has CUDA but no GPU was found: update the NVIDIA driver and restart.')
