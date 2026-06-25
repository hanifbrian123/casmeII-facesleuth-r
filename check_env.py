import torch, torchvision, cv2, timm, pandas, sklearn
print("PyTorch     :", torch.__version__)
print("TorchVision :", torchvision.__version__)
print("CUDA avail  :", torch.cuda.is_available())
print("GPU name    :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "—")
print("OpenCV      :", cv2.__version__)
print("TV-L1 ada?  :", hasattr(cv2, "optflow"))
print("timm        :", timm.__version__)