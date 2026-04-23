import torch
import torch.nn as nn
import torch.nn.functional as F

class AnatomicalAttention(nn.Module):
    """解剖注意力机制 - 聚焦胰腺中心区域"""
    def __init__(self, channels, reduction=16):
        super(AnatomicalAttention, self).__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)
        self.sigmoid = nn.Sigmoid()
        
    def forward(self, x):
        b, c, h, w = x.size()
        
        # 空间位置编码（高斯分布，中心权重高）
        center_y, center_x = h // 2, w // 2
        y = torch.arange(h, dtype=torch.float32, device=x.device)
        x_coord = torch.arange(w, dtype=torch.float32, device=x.device)
        yy, xx = torch.meshgrid(y, x_coord, indexing='ij')
        
        distance = torch.sqrt((yy - center_y)**2 + (xx - center_x)**2)
        spatial_weight = torch.exp(-distance / (max(h, w) / 4))
        spatial_weight = spatial_weight.unsqueeze(0).unsqueeze(0)
        
        se = F.adaptive_avg_pool2d(x, 1).view(b, c)
        se = self.fc1(se)
        se = F.relu(se)
        se = self.fc2(se)
        se = self.sigmoid(se).view(b, c, 1, 1)
        
        return x * se * spatial_weight

class ConvBlock(nn.Module):
    """卷积块"""
    def __init__(self, in_channels, out_channels):
        super(ConvBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.relu(x)
        return x

class ImprovedUNet(nn.Module):
    """改进的2D U-Net架构"""
    def __init__(self, in_channels=1, out_channels=1, features=None, use_attention=True):
        super(ImprovedUNet, self).__init__()
        if features is None:
            features = [64, 128, 256, 512]
        
        self.use_attention = use_attention
        self.features = features
        
        # 编码器
        self.encoder = nn.ModuleList()
        self.pools = nn.ModuleList()
        
        in_ch = in_channels
        for feat in features:
            self.encoder.append(ConvBlock(in_ch, feat))
            self.pools.append(nn.MaxPool2d(2, 2))
            in_ch = feat
        
        # 底层
        self.bottleneck = ConvBlock(features[-1], features[-1] * 2)
        
        # 解码器
        self.decoder = nn.ModuleList()
        self.upsamples = nn.ModuleList()
        
        for i in range(len(features) - 1, -1, -1):
            self.upsamples.append(nn.ConvTranspose2d(features[i] * 2, features[i], 2, 2))
            self.decoder.append(ConvBlock(features[i] * 2, features[i]))
        
        self.final_conv = nn.Conv2d(features[0], out_channels, 1)
        
        if use_attention:
            self.attention = AnatomicalAttention(features[0])
    
    def forward(self, x):
        # 编码
        skip_connections = []
        for encoder, pool in zip(self.encoder, self.pools):
            x = encoder(x)
            skip_connections.append(x)
            x = pool(x)
        
        # 底层
        x = self.bottleneck(x)
        
        # 解码
        for i, (upsample, decoder) in enumerate(zip(self.upsamples, self.decoder)):
            x = upsample(x)
            skip = skip_connections[len(skip_connections) - 1 - i]
            
            # Boundary-Enhanced Skip Connection
            skip_grad = torch.abs(skip[:, :, :-1, :] - skip[:, :, 1:, :])
            skip_grad = F.pad(skip_grad, (0, 0, 0, 1))
            boundary_weight = torch.sigmoid(skip_grad)
            skip_enhanced = skip * (1 + boundary_weight)
            
            x = torch.cat([x, skip_enhanced], 1)
            x = decoder(x)
        
        if self.use_attention:
            x = self.attention(x)
        
        x = self.final_conv(x)
        x = torch.sigmoid(x)
        
        return x