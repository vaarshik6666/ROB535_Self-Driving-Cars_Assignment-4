"""
Code written by Joey Wilson, 2023.
"""

import numpy as np
from torch.utils.data import Dataset
from PIL import Image
import torch
import os
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms

# Default transforms
def transform_train():
    transform = transforms.Compose(
        [transforms.ToTensor(),
         transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    return transform


def transform_test():
    transform = transforms.Compose(
        [transforms.ToTensor(),
         transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))])
    return transform


# Data loader for the image segmentation data
class ImageSegmentation(Dataset):
    def __init__(self, root, split, transform=None, device="cpu"):
        self.root = root
        self.split = split
        self.transform = transform
        self.device = device

        self.dir = os.path.join(root, split)
        self.camera_files = sorted(os.listdir(os.path.join(self.dir, "Camera")))
        if self.split != "Test":
            self.seg_files = sorted(os.listdir(os.path.join(self.dir, "Labels")))

    def __len__(self):
        return len(self.camera_files)

    # Some good ideas here would be to crop a smaller section of the image
    # And add random flipping
    # Make sure the same augmentation is applied to image and label
    def image_augmentation(self, img_mat, label_mat):
      H, W = img_mat.shape[:2]
      ch, cw = (H * 3 // 4) // 4 * 4, (W * 3 // 4) // 4 * 4
      top = np.random.randint(0, H - ch + 1)
      left = np.random.randint(0, W - cw + 1)
      img_mat = img_mat[top:top + ch, left:left + cw]
      label_mat = label_mat[top:top + ch, left:left + cw]
      if np.random.rand() < 0.5:
        img_mat = img_mat[:, ::-1]
        label_mat = label_mat[:, ::-1]
      return np.ascontiguousarray(img_mat), np.ascontiguousarray(label_mat)

    # Return indexed item in dataset
    def __getitem__(self, index):
        file_name = os.path.join(self.dir, "Camera", self.camera_files[index])
        img = Image.open(file_name)
        img_mat = np.copy(np.asarray(img)[:, :, :3])
        if self.split != "Test":
            labeled_img = Image.open(os.path.join(self.dir, "Labels", self.seg_files[index]))
            label_mat = np.copy(np.asarray(labeled_img)[:, :, :3])
        else:
            label_mat = np.zeros_like(img_mat)
        if self.split == "Train":
            img_mat, label_mat = self.image_augmentation(img_mat, label_mat)
        return self.transform(img_mat), torch.tensor(label_mat, device=self.device)

    # Combine data within the batch
    def collate_fn(self, data):
        B = len(data)
        img_batch = torch.stack([data[i][0] for i in range(B)]).to(self.device)
        label_batch = torch.stack([data[i][1] for i in range(B)]).to(self.device)
        return img_batch, label_batch


# Basic convolution block with a 2D convolution, ReLU, and BatchNorm layer
# Conv with kernel size 2, stride 2, and padding 0 decreases the size of the image by half
# Conv with kernel size 3, stride 1, padding 1 keeps the image size constant
class ConvBlockStudent(nn.Module):
    def __init__(self, c_in, c_out, ds=False):
        super().__init__()
        if ds:
          self.net = nn.Sequential(
              nn.Conv2d(c_in, c_out, 2, stride=2, padding=0),
              nn.LeakyReLU(0.1),
              nn.BatchNorm2d(c_out),
              nn.Conv2d(c_out, c_out, 3, stride=1, padding=1),
              nn.LeakyReLU(0.1),
              nn.BatchNorm2d(c_out),
          )
        else:
          self.net = nn.Sequential(
              nn.Conv2d(c_in, c_out, 3, stride=1, padding=1),
              nn.LeakyReLU(0.1),
              nn.BatchNorm2d(c_out),
              nn.Conv2d(c_out, c_out, 3, stride=1, padding=1),
              nn.LeakyReLU(0.1),
              nn.BatchNorm2d(c_out),
          )

    def forward(self, x):
        return self.net(x)


# This is a basic U Net class. The decoder downsamples the image resolution at each level
# The encoder fuses information from the same resolution from the encoder at each level
# With a convolution operation. 

# In the encoder, we perform upsampling to ensure the same resolution with simple
# bilinear interpolation. An alternative to this is transposed convolution: 
# https://pytorch.org/docs/stable/generated/torch.nn.ConvTranspose2d.html
# https://lmb.informatik.uni-freiburg.de/people/ronneber/u-net/
class UNetStudent(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.pre = ConvBlockStudent(3, 16)

        self.down1 = ConvBlockStudent(16, 32, ds=True)

        self.down2 = ConvBlockStudent(32, 64, ds=True)

        self.up1 = ConvBlockStudent(64+32, 32)

        self.up0 = ConvBlockStudent(32+16, 32)

        self.out = nn.Conv2d(32, num_classes, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        # Encoder
        x0 = self.pre(x)
        x1 = self.down1(x0)
        x2 = self.down2(x1)

        # Going up 1st layer
        B, __, H, W = x1.shape
        x2 = F.interpolate(x2, (H, W))
        x2 = torch.cat([x1, x2], dim=1)
        x1 = self.up1(x2)

        # Going up 0th layer
        B, __, H, W = x0.shape
        x1 = F.interpolate(x1, (H, W))
        x1 = torch.cat([x0, x1], dim=1)
        x = self.up0(x1)
        return self.out(x)


def IoU(targets, predictions, num_classes, ignore_index=0):
  intersections = torch.zeros(num_classes, device=targets.device)
  unions = torch.zeros_like(intersections)
  counts = torch.zeros_like(intersections)
  valid_mask = targets != ignore_index
  targets = targets[valid_mask]
  predictions = predictions[valid_mask]
  for c in range(num_classes):
    pred_c = predictions == c
    targ_c = targets == c
    intersections[c] = torch.sum(pred_c & targ_c)
    unions[c] = torch.sum(pred_c | targ_c) + 0.00001
    counts[c] = torch.sum(targ_c)
  iou = intersections / unions
  iou[counts == 0] = 1
  keep = torch.arange(num_classes, device=targets.device) != ignore_index
  miou = torch.mean(iou[keep])
  return iou, miou

# Ensure the below steps:

# Apply random cropping to learn position-invariant features by cropping a fixed-size portion at random locations
# Use random horizontal flipping for augmenting different perspectives and positions of features (apply to both image and label)
# Downsample and upsample feature channels to preserve spatial details while leveraging deep feature representations
# Add a second convolution layer in downsampling blocks (ds=True) for enhanced feature extraction
# Replace ReLU with LeakyReLU for better gradient flow in low-activation regions
# Incorporate color jitter in the augmentation block to improve robustness to color variations
# Add additional layers to the UNet architecture for capturing more complex feature hierarchies
 