import os,cv2
from structure.datasets import get_datasets
import numpy as np
import matplotlib.pyplot as plt

def visualize_augmentation(dataset, num_samples=5):
    """
    可视化数据增强效果
    :param dataset: 数据集对象
    :param num_samples: 要显示的样本数量
    """
    # 随机选择样本
    indices = np.random.choice(len(dataset), num_samples, replace=False)
    
    plt.figure(figsize=(15, 10))
    
    for i, idx in enumerate(indices):
        # 获取原始图像和增强后的图像
        img_tensor, label = dataset[idx]
        
        # 将张量转换为OpenCV格式
        img_np = img_tensor.numpy().transpose(1, 2, 0)
        
        # 反归一化
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        img_np = std * img_np + mean
        img_np = np.clip(img_np, 0, 1)
        
        # 转换为BGR格式
        img_bgr = cv2.cvtColor((img_np * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
        
        # 显示图像
        plt.subplot(1, num_samples, i+1)
        plt.imshow(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB))
        plt.title(f"Label: {label}")
        plt.axis('off')
    
    plt.tight_layout()
    plt.show()

# 使用示例
if __name__ == "__main__":
    # 获取数据集
    train_dataset, test_dataset = get_datasets()
    
    print(f"训练集大小: {len(train_dataset)}")
    print(f"测试集大小: {len(test_dataset)}")
    
    # 可视化训练集的数据增强效果
    print("\n训练集数据增强效果:")
    visualize_augmentation(train_dataset, num_samples=15)
    
    # 可视化测试集的预处理效果
    print("\n测试集预处理效果:")
    visualize_augmentation(test_dataset, num_samples=15)
            