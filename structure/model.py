import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F
from torch.cuda.amp import autocast

class EfficientNetV2Finetuned(nn.Module):
    def __init__(self, num_classes=200, pretrained=True, dropout=0.3):
        super().__init__()
        
        # 加载预训练的EfficientNetV2-L模型
        self.backbone = models.efficientnet_v2_l(pretrained=pretrained)
        
        # 移除原始分类器
        self.features = self.backbone.features
        
        # 通道注意力模块
        self.se_block = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(512, 32, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(32, 512, 1),
            nn.Sigmoid()
        )
        
        # 特征融合模块
        self.feature_fusion = nn.Sequential(
            nn.Conv2d(512, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.SiLU(inplace=True),
            nn.Dropout2d(dropout/2)
        )
        
        # 多尺度特征池化
        self.pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.AdaptiveMaxPool2d(1)
        )
        
        # 分类器头部
        self.classifier = nn.Sequential(
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes)
        )

        # 辅助分类器
        self.aux_classifier = nn.Sequential(
            nn.Linear(512, num_classes)
        )
        
        # 梯度检查点
        self.use_gradient_checkpointing = False

    def forward(self, x):
        # 特征提取
        if self.use_gradient_checkpointing and self.training:
            x = torch.utils.checkpoint.checkpoint(self.features, x)
        else:
            x = self.features(x)
        
        # 注意力加权
        se_weights = self.se_block(x)
        x_att = x * se_weights
        
        # 辅助分支
        aux_pool = self.pool(x_att)
        aux_pool = torch.cat([aux_pool[0], aux_pool[1]], dim=1)
        aux_pool = aux_pool.view(aux_pool.size(0), -1)
        aux_out = self.aux_classifier(aux_pool)
        
        # 特征融合
        fused = self.feature_fusion(x_att)
        
        # 多尺度池化
        avg_pool = F.adaptive_avg_pool2d(fused, (1, 1))
        max_pool = F.adaptive_max_pool2d(fused, (1, 1))
        pooled = torch.cat([avg_pool, max_pool], dim=1)
        
        # 展平
        pooled = pooled.view(pooled.size(0), -1)
        
        # 主分类
        main_out = self.classifier(pooled)
        
        return main_out, aux_out

    def enable_gradient_checkpointing(self):
        self.use_gradient_checkpointing = True