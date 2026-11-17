import torch
from model1 import myImageFusion

model=myIFCNN(fuse_scheme=0)
torch.save(model.state_dict(), "snapshots/IFCNN-MAX.pth")
model=myIFCNN(fuse_scheme=1)
torch.save(model.state_dict(), "snapshots/IFCNN-SUM.pth")
model=myIFCNN(fuse_scheme=2)
torch.save(model.state_dict(), "snapshots/IFCNN-MEAN.pth")