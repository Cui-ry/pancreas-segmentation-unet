# 模型配置
MODEL = {
    'in_channels': 1,
    'out_channels': 1,
    'features': [64, 128, 256, 512],
    'use_attention': True,
}

# 训练配置
TRAIN = {
    'num_epochs': 100,
    'batch_size': 16,
    'learning_rate': 1e-3,
    'weight_decay': 1e-5,
    'early_stopping_patience': 15,
    'val_check_interval': 1,
    'num_workers': 4,
}

# 损失函数权重
LOSS = {
    'alpha': 1.0,      # Dice Loss权重
    'beta': 1.0,       # Focal Loss权重
    'gamma': 0.5,      # Boundary Loss权重
    'delta': 0.1,      # Topology Loss权重
    'focal_alpha': 0.25,
    'focal_gamma': 2.0,
}

# 数据配置
DATA = {
    'train_path': 'data/train',
    'val_path': 'data/val',
    'test_path': 'data/test',
    'image_size': 512,
    'cache_processed': False,
}

# 预处理配置
PREPROCESSING = {
    'normalize_method': 'z_score',
    'intensity_standardization': True,
    'roi_crop': True,
    'roi_margin': 20,
    'use_wavelet': True,
    'wavelet_level': 2,
    'use_clahe': True,
    'clahe_clip_limit': 2.0,
}

# 推理配置
INFERENCE = {
    'confidence_threshold': 0.5,
    'use_crf': True,
    'crf_iterations': 5,
    'use_morphology': True,
    'morphology_kernel_size': 3,
    'remove_small_objects': True,
    'min_object_area': 100,
    'smooth_boundary': True,
    'smooth_sigma': 1.0,
}

DEVICE = 'cuda'

CHECKPOINTS = {
    'save_dir': 'checkpoints',
    'save_freq': 5,
    'keep_best': True,
}

LOGGING = {
    'log_dir': 'logs',
    'tensorboard': True,
    'log_freq': 10,
}