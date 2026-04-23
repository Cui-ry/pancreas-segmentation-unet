import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt
import numpy as np

class DiceLoss(nn.Module):
    """Dice损失"""
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        pred_flat = pred.view(-1)
        target_flat = target.view(-1)
        
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum()
        
        dice = 1 - (2 * intersection + self.smooth) / (union + self.smooth)
        return dice

class FocalLoss(nn.Module):
    """Focal损失"""
    def __init__(self, alpha=0.25, gamma=2.0):
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
    
    def forward(self, pred, target):
        bce = F.binary_cross_entropy(pred, target, reduction='none')
        p = pred
        weight = self.alpha * (1 - p) ** self.gamma
        focal = (weight * bce).mean()
        return focal

class BoundaryLoss(nn.Module):
    """边界损失"""
    def __init__(self, smooth=1e-6):
        super(BoundaryLoss, self).__init__()
        self.smooth = smooth
    
    def forward(self, pred, target):
        target_np = target.detach().cpu().numpy()
        boundary_distance = np.zeros_like(target_np)
        
        for i in range(target_np.shape[0]):
            fg_dist = distance_transform_edt(target_np[i, 0] > 0.5)
            bg_dist = distance_transform_edt(target_np[i, 0] <= 0.5)
            boundary_distance[i, 0] = np.minimum(fg_dist, bg_dist)
        
        boundary_distance = torch.tensor(boundary_distance, device=pred.device, dtype=torch.float32)
        boundary_weight = torch.exp(-boundary_distance / 10)
        loss = (F.binary_cross_entropy(pred, target, reduction='none') * boundary_weight).mean()
        
        return loss

class TopologyLoss(nn.Module):
    """拓扑损失"""
    def __init__(self):
        super(TopologyLoss, self).__init__()
    
    def forward(self, pred, target):
        pred_binary = (pred > 0.5).float()
        kernel = torch.tensor([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        kernel = kernel.to(pred.device)
        
        dilated = F.max_pool2d(pred_binary, kernel_size=3, stride=1, padding=1)
        connectivity_loss = F.mse_loss(dilated, pred_binary)
        
        return connectivity_loss * 0.5

class CombinedLoss(nn.Module):
    """组合损失函数"""
    def __init__(self, alpha=1.0, beta=1.0, gamma=0.5, delta=0.1, 
                 focal_alpha=0.25, focal_gamma=2.0):
        super(CombinedLoss, self).__init__()
        self.dice_loss = DiceLoss()
        self.focal_loss = FocalLoss(focal_alpha, focal_gamma)
        self.boundary_loss = BoundaryLoss()
        self.topology_loss = TopologyLoss()
        
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
    
    def forward(self, pred, target):
        dice = self.dice_loss(pred, target)
        focal = self.focal_loss(pred, target)
        boundary = self.boundary_loss(pred, target)
        topology = self.topology_loss(pred, target)
        
        total_loss = (self.alpha * dice + 
                     self.beta * focal + 
                     self.gamma * boundary + 
                     self.delta * topology)
        
        return total_loss