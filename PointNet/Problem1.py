"""
Code written by Joey Wilson, 2023.
"""

from sys import _xoptions
import numpy as np
import torch
import os
import torch.nn as nn
from torch.utils.data import Dataset


class PointLoader(Dataset):
  def __init__(self, root, remap_array, data_split="Train",
              device="cpu", max_size=40000):
    self.root = root
    self.velo_dir = os.path.join(root, "velodyne_ds")
    self.velo_files = sorted(os.listdir(self.velo_dir))
    self.split = data_split
    if not self.split == "Test":
      self.label_dir = os.path.join(root, "labels_ds")
      self.label_files = sorted(os.listdir(self.label_dir))
    self.device = device
    self.remap_array = remap_array
    self.max_size = max_size
  
  def __len__(self):
    return len(self.velo_files)

  def __getitem__(self, index):
    # PointNet typically operates on 3-channel input data corresponding to the x, y, and z.
    # Load point cloud
    velo_file = os.path.join(self.velo_dir, self.velo_files[index])
    pc = np.fromfile(velo_file, dtype=np.float32).reshape(-1, 4)[:, :3]
    # Test set has no available ground truth
    if self.split == "Test":
      return pc, None
    # Load labels
    label_file = os.path.join(self.label_dir, self.label_files[index])
    label = np.fromfile(label_file, dtype=np.int32).reshape(-1)
    label = label & 0xFFFF
    label = self.remap_array[label]
    # Downsample the points
    if self.split == "Train":
      indices = np.random.permutation(pc.shape[0])[:self.max_size]
      pc = pc[indices, :]
      label = label[indices]
    return pc, label

  def collate_fn(self, data):
    B = len(data)
    pc_numpy = [data[i][0] for i in range(B)]
    torch_pc = torch.tensor(np.array(pc_numpy), device=self.device)
    label_numpy = [data[i][1] for i in range(B)]
    torch_label = torch.tensor(np.array(label_numpy), device=self.device)
    return torch_pc, torch_label 

class PointNetEncoder(nn.Module):
  def __init__(self, cs, linear_out=None):
    super().__init__()
    # cs is a list of channel sizes e.g. [3, 64, num_classes]
    # Each layer i contains a linear layer from 
    # cs [i-1] to cs[i]
    # and a ReLU nonlinearity 
    # linear_out is in the case this is the last layer of the network
    self.net = torch.nn.Sequential()
    for i in range(1, len(cs)):
      self.net.add_module("Lin" + str(i), nn.Linear(cs[i-1], cs[i]))
      self.net.add_module("Bn" + str(i), nn.BatchNorm1d(cs[i]))
      self.net.add_module("ReLU" + str(i), nn.ReLU())
      self.net.add_module("ReLU" + str(i), None)
      
    if linear_out is not None:
      # TODO: Replace None with a linear layer from cs[i] to linear_out
      self.net.add_module("LinFinal", nn.Linear(cs[i], linear_out))

  def forward(self, x):
    # Input x is a BxNxC matrix where N is number of points
    B, N, C = x.shape
    x = x.view(B * N, C)
    x = self.net(x)
    x = x.view(B, N, -1)
    return x
    
# This module learns to combines global and local point features
class PointNetModule(nn.Module):
  def __init__(self, cs_en, cs_dec, num_classes=20):
    super().__init__()
    self.enc = PointNetEncoder(cs_en)
    self.dec = PointNetEncoder(cs_dec, linear_out=num_classes)
    self.dec = None

  def forward(self, x):
    B, N, C = x.shape
    # Encoder
    point_feats = self.enc(x)
    global_feats = torch.max(point_feats, dim=1)[0]
    global_feats = global_feats.view(B, 1, -1).repeat(1, N, 1)
    joint_feats = torch.cat([point_feats, global_feats], dim=2)
    out = self.dec(joint_feats)
    return out
    
# This module adds a T-Net
class PointNetFull(nn.Module):
  def __init__(self, cs_en, cs_dec, cs_t_en, cs_t_dec):
    super().__init__()
    self.t_enc = PointNetEncoder(cs_t_en)
    self.t_dec = PointNetEncoder(cs_t_dec, linear_out=9)
    self.joint_enc = PointNetModule(cs_en, cs_dec)

  def forward(self, x):
    B, N, C = x.shape
    # T-Net
    t_feats = self.t_enc(x)
    t_feats = torch.max(t_feats, dim=1)[0]
    t_feats = t_feats.view(B, 1, -1)
    t_feats = self.t_dec(t_feats)
    point_trans = t_feats.view(B, 3, 3)
    point_trans = point_trans + torch.eye(3, device=x.device).unsqueeze(0)
    transformed_points = torch.bmm(x, point_trans)
    output_preds = self.joint_enc(transformed_points)
    return output_preds


# Compute the per-class iou and miou
def IoU(targets, predictions, num_classes, ignore_index=0):
  intersections = torch.zeros(num_classes, device=targets.device)
  unions = torch.zeros_like(intersections)
  counts = torch.zeros_like(intersections)
  valid_mask = targets != ignore_index
  targets = targets[valid_mask]
  predictions = predictions[valid_mask]
  # Loop over classes and update the counts, unions, and intersections
  for c in range(num_classes):
    pred_c = predictions == c
    targ_c = targets == c
    intersections[c] = torch.sum(pred_c & targ_c)
    unions[c] = torch.sum(pred_c | targ_c) + 0.00001
    counts[c] = torch.sum(targ_c)
  # Per-class IoU
  # Make sure to set iou for classes with no points to 1
  iou = intersections / unions
  # Calculate mean, ignoring ignore index
  iou[counts == 0] = 1
  keep = torch.arange(num_classes, device=targets.device) != ignore_index
  miou = torch.mean(iou[keep])
  return iou, miou


#Ensure the below steps:

# Use BatchNorm1d in PointNetEncoder for feature scaling and faster convergence
# Add ReLU activations after linear layers in PointNetEncoder for non-linear feature extraction
# Perform max pooling to extract global features in PointNetModule
# Predict and apply a 3x3 affine transformation matrix using T-Net for point cloud alignment
# Use torch.bmm for batch-wise multiplication with the transformation matrix
# Concatenate local and global features in the joint feature space for richer representation
# Include BatchNorm1d and ReLU layers in the decoder to stabilize training and enhance feature learning
# Add a small epsilon (0.00001) to IoU union calculations to prevent division by zero
# Exclude invalid indices (ignore_index) during IoU and mIoU calculations for accurate metrics


    

