import torch
import torch.nn.functional as F
import numpy as np
import cv2
from scipy import ndimage

try:
    import pydensecrf.densecrf as dcrf
    HAS_CRF = True
except ImportError:
    HAS_CRF = False

class Inference:
    """推理与完整后处理模块"""
    def __init__(self, model, config=None, device='cuda'):
        self.model = model
        self.config = config or {}
        self.device = device
        self.model.to(device)
        self.model.eval()
    
    def predict_single(self, image, use_crf=True):
        """单张图像推理"""
        with torch.no_grad():
            if isinstance(image, np.ndarray):
                if image.dtype == np.uint8:
                    image = image.astype(np.float32) / 255.0
                image = torch.from_numpy(image).unsqueeze(0).unsqueeze(0).to(self.device)
            
            pred = self.model(image)
            pred_probability = pred.squeeze().cpu().numpy()
        
        processed_mask = self.post_process(pred_probability, use_crf=use_crf)
        
        return pred_probability, processed_mask
    
    def post_process(self, pred_probability, use_crf=True):
        """完整后处理流程"""
        # 1. 置信度阈值过滤
        confidence_threshold = self.config.get('confidence_threshold', 0.5)
        mask = (pred_probability > confidence_threshold).astype(np.uint8)
        
        # 2. 形态学操作
        if self.config.get('use_morphology', True):
            kernel_size = self.config.get('morphology_kernel_size', 3)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)
        
        # 3. 连通域分析
        if self.config.get('remove_small_objects', True):
            mask = self._remove_small_objects(
                mask, 
                min_size=self.config.get('min_object_area', 100)
            )
        
        # 4. CRF优化
        if use_crf and self.config.get('use_crf', True) and HAS_CRF:
            pred_rgb = np.stack([pred_probability, pred_probability, pred_probability], axis=-1)
            mask = self._apply_crf(pred_rgb, iterations=self.config.get('crf_iterations', 5))
        
        # 5. 边界平滑
        if self.config.get('smooth_boundary', True):
            sigma = self.config.get('smooth_sigma', 1.0)
            mask = cv2.GaussianBlur(mask.astype(np.float32), (3, 3), sigma)
            mask = (mask > 0.5).astype(np.uint8)
        
        return mask
    
    @staticmethod
    def _remove_small_objects(mask, min_size=100):
        """移除小对象"""
        labeled, num_features = ndimage.label(mask)
        sizes = ndimage.sum(mask, labeled, range(num_features + 1))
        
        mask_cleaned = np.zeros_like(mask)
        for i in range(1, num_features + 1):
            if sizes[i] >= min_size:
                mask_cleaned[labeled == i] = 1
        
        return mask_cleaned
    
    @staticmethod
    def _apply_crf(image_rgb, mask_init=None, iterations=5):
        """CRF优化"""
        h, w = image_rgb.shape[:2]
        d = dcrf.DenseCRF2D(w, h, 2)
        
        if mask_init is None:
            probs = image_rgb[..., 0]
        else:
            probs = mask_init.astype(np.float32)
        
        U = np.array([[1 - probs.flatten()], [probs.flatten()]])
        d.setUnaryEnergy(-np.log(U + 1e-6))
        d.addPairwiseGaussian(sxy=3, compat=3)
        
        image_rgb_uint8 = (image_rgb * 255).astype(np.uint8)
        d.addPairwiseBilateral(sxy=80, srgb=13, rgbim=image_rgb_uint8, compat=10)
        
        Q = d.inference(iterations)
        map_prob = np.argmax(Q, axis=0).reshape((h, w))
        
        return map_prob.astype(np.uint8)
    
    @staticmethod
    def compute_metrics(pred, target):
        """计算评估指标"""
        pred_flat = pred.flatten()
        target_flat = target.flatten()
        
        intersection = np.sum(pred_flat * target_flat)
        dice = 2 * intersection / (np.sum(pred_flat) + np.sum(target_flat) + 1e-6)
        union = np.sum(pred_flat) + np.sum(target_flat) - intersection
        iou = intersection / (union + 1e-6)
        
        tp = np.sum(pred_flat * target_flat)
        fn = np.sum((1 - pred_flat) * target_flat)
        sensitivity = tp / (tp + fn + 1e-6)
        
        tn = np.sum((1 - pred_flat) * (1 - target_flat))
        fp = np.sum(pred_flat * (1 - target_flat))
        specificity = tn / (tn + fp + 1e-6)
        
        return {
            'dice': dice,
            'iou': iou,
            'sensitivity': sensitivity,
            'specificity': specificity
        }