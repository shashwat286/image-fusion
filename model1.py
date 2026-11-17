import torch
import math
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

# --------------------------------------------------------------
# 1️⃣  Channel‑wise Adaptive Activation (CAA)
# --------------------------------------------------------------
class ChannelWiseAdaptiveAct(nn.Module):
    """Learn a per‑channel mixture of ReLU, LeakyReLU, and Mish.

    For each output channel we keep a 3‑dimensional gate vector that is
    soft‑maxed to obtain mixing coefficients:
        out = α·ReLU(x) + β·LeakyReLU(x) + γ·Mish(x)
    where α+β+γ = 1 for every channel.
    """
    def __init__(self, out_channels: int):
        super().__init__()
        # (C, 3) – randomly initialised, will be learned.
        self.gates = nn.Parameter(torch.randn(out_channels, 3))

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        # Softmax over the 3 activation choices per channel → (C, 3)
        w = torch.softmax(self.gates, dim=1)  # (C,3)
        # Compute each activation once (vectorised)
        relu  = F.relu(x)
        lrelu = F.leaky_relu(x, negative_slope=0.01)
        mish  = x * torch.tanh(F.softplus(x))
        # Reshape mixing weights for broadcasting: (1, C, 1, 1)
        w = w.t().unsqueeze(0).unsqueeze(-1).unsqueeze(-1)  # (3,1,1,1)
        # Blend the three activations
        out = w[0] * relu + w[1] * lrelu + w[2] * mish
        return out

# --------------------------------------------------------------
# 2️⃣  Convolution block that uses the adaptive activation
# --------------------------------------------------------------
class ConvBlock(nn.Module):
    def __init__(self, inplane, outplane):
        super(ConvBlock, self).__init__()
        self.padding = (1, 1, 1, 1)
        self.conv = nn.Conv2d(inplane, outplane, kernel_size=3, padding=0, stride=1, bias=False)
        self.bn = nn.BatchNorm2d(outplane)
        # Replace fixed ReLU with the adaptive activation
        self.activation = ChannelWiseAdaptiveAct(outplane)

    def forward(self, x):
        out = F.pad(x, self.padding, 'replicate')
        out = self.conv(out)
        out = self.bn(out)
        out = self.activation(out)
        return out

# --------------------------------------------------------------
# 3️⃣  ImageFusion network (renamed from IFCNN)
# --------------------------------------------------------------
class ImageFusion(nn.Module):
    def __init__(self, resnet, fuse_scheme=0):
        super(ImageFusion, self).__init__()
        self.fuse_scheme = fuse_scheme  # 0=MAX, 1=SUM, 2=MEAN
        self.conv2 = ConvBlock(64, 64)
        self.conv3 = ConvBlock(64, 64)
        self.conv4 = nn.Conv2d(64, 3, kernel_size=1, padding=0, stride=1, bias=True)

        # Initialise convolution weights (He normal)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))

        # Freeze pretrained ResNet101 conv1 and adapt stride/padding
        for p in resnet.parameters():
            p.requires_grad = False
        self.conv1 = resnet.conv1
        self.conv1.stride = 1
        self.conv1.padding = (0, 0)

    # ----- fusion helpers (unchanged) -----
    def tensor_max(self, tensors):
        max_tensor = None
        for i, tensor in enumerate(tensors):
            max_tensor = tensor if i == 0 else torch.max(max_tensor, tensor)
        return max_tensor

    def tensor_sum(self, tensors):
        sum_tensor = None
        for i, tensor in enumerate(tensors):
            sum_tensor = tensor if i == 0 else sum_tensor + tensor
        return sum_tensor

    def tensor_mean(self, tensors):
        sum_tensor = None
        for i, tensor in enumerate(tensors):
            sum_tensor = tensor if i == 0 else sum_tensor + tensor
        return sum_tensor / len(tensors)

    def operate(self, operator, tensors):
        return [operator(tensor) for tensor in tensors]

    def tensor_padding(self, tensors, padding=(1, 1, 1, 1), mode='constant', value=0):
        return [F.pad(tensor, padding, mode=mode, value=value) for tensor in tensors]

    # -----------------------------------------------------
    def forward(self, *tensors):
        # Feature extraction
        outs = self.tensor_padding(tensors=tensors, padding=(3, 3, 3, 3), mode='replicate')
        outs = self.operate(self.conv1, outs)
        outs = self.operate(self.conv2, outs)
        outs = self.operate(self.conv3, outs)

        # Feature fusion
        if self.fuse_scheme == 0:
            out = self.tensor_max(outs)
        elif self.fuse_scheme == 1:
            out = self.tensor_sum(outs)
        elif self.fuse_scheme == 2:
            out = self.tensor_mean(outs)
        else:
            out = self.tensor_max(outs)

        # Feature reconstruction
        out = self.conv4(out)
        return out

# --------------------------------------------------------------
# 4️⃣  Helper to instantiate the network (renamed)
# --------------------------------------------------------------
def myImageFusion(fuse_scheme=0):
    """Create an ImageFusion model with the specified fusion scheme.

    fuse_scheme: 0 → MAX, 1 → SUM, 2 → MEAN
    """
    resnet = models.resnet101(pretrained=True)
    model = ImageFusion(resnet, fuse_scheme=fuse_scheme)
    return model

import torch
import math
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models


# My Convolution Block
class ConvBlock(nn.Module):
    def __init__(self, inplane, outplane):
        super(ConvBlock, self).__init__()
        self.padding = (1, 1, 1, 1)
        self.conv = nn.Conv2d(inplane, outplane, kernel_size=3, padding=0, stride=1, bias=False)
        self.bn = nn.BatchNorm2d(outplane)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = F.pad(x, self.padding, 'replicate')
        out = self.conv(out)
        out = self.bn(out)
        out = self.relu(out)
        return out

    
class IFCNN(nn.Module):
    def __init__(self, resnet, fuse_scheme=0):
        super(IFCNN, self).__init__()
        self.fuse_scheme = fuse_scheme # MAX, MEAN, SUM
        self.conv2 = ConvBlock(64, 64)
        self.conv3 = ConvBlock(64, 64)
        self.conv4 = nn.Conv2d(64, 3, kernel_size=1, padding=0, stride=1, bias=True)

        # Initialize parameters for other parameters
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))

        # Initialize conv1 with the pretrained resnet101 and freeze its parameters
        for p in resnet.parameters():
            p.requires_grad = False
        self.conv1 = resnet.conv1
        self.conv1.stride = 1
        self.conv1.padding = (0, 0)

    def tensor_max(self, tensors):
        max_tensor = None
        for i, tensor in enumerate(tensors):
            if i == 0:
                max_tensor = tensor
            else:
                max_tensor = torch.max(max_tensor, tensor)
        return max_tensor

    def tensor_sum(self, tensors):
        sum_tensor = None
        for i, tensor in enumerate(tensors):
            if i == 0:
                sum_tensor = tensor
            else:
                sum_tensor = sum_tensor + tensor
        return sum_tensor

    def tensor_mean(self, tensors):
        sum_tensor = None
        for i, tensor in enumerate(tensors):
            if i == 0:
                sum_tensor = tensor
            else:
                sum_tensor = sum_tensor + tensor
        mean_tensor = sum_tensor / len(tensors)
        return mean_tensor

    def operate(self, operator, tensors):
        out_tensors = []
        for tensor in tensors:
            out_tensor = operator(tensor)
            out_tensors.append(out_tensor)
        return out_tensors

    def tensor_padding(self, tensors, padding=(1, 1, 1, 1), mode='constant', value=0):
        out_tensors = []
        for tensor in tensors:
            out_tensor = F.pad(tensor, padding, mode=mode, value=value)
            out_tensors.append(out_tensor)
        return out_tensors

    def forward(self, *tensors):
        # Feature extraction
        outs = self.tensor_padding(tensors=tensors, padding=(3, 3, 3, 3), mode='replicate')
        outs = self.operate(self.conv1, outs)
        outs = self.operate(self.conv2, outs)
        
        # Feature fusion
        if self.fuse_scheme == 0: # MAX
            out = self.tensor_max(outs)
        elif self.fuse_scheme == 1: # SUM
            out = self.tensor_sum(outs)
        elif self.fuse_scheme == 2: # MEAN
            out = self.tensor_mean(outs)
        else: # Default: MAX
            out = self.tensor_max(outs)
        
        # Feature reconstruction
        out = self.conv3(out)
        out = self.conv4(out)
        return out


def myIFCNN(fuse_scheme=0):
    # pretrained resnet101
    resnet = models.resnet101(pretrained=True)
    # our model
    model = IFCNN(resnet, fuse_scheme=fuse_scheme)
    print(model)
    return model

