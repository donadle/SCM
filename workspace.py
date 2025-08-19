import torch
import torch.nn as nn

# 创建输入张量 (64通道, 28x28)
x = torch.randn(1, 64, 28, 28)

# 分组卷积 (分为4组)
group_conv = nn.Conv2d(
    in_channels=64, 
    out_channels=64, 
    kernel_size=3, 
    groups=4
)

# 应用分组卷积
output = group_conv(x)
print(f"输入尺寸: {x.shape}\n输出尺寸: {output.shape}")