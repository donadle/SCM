import torch, os, cv2
import torch.nn as nn
import torchvision as tv
from torch.utils.data import Dataset
import torchvision.transforms as transforms
import numpy as np
from sklearn.model_selection import train_test_split
from params import Params

class TransformedSubset(Dataset):
    def __init__(self, dataset, indices, transform=None):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform
        
    def __len__(self):
        return len(self.indices)
        
    def __getitem__(self, idx):
        # 直接通过原始数据集获取样本
        img, label = self.dataset[self.indices[idx]]
        if self.transform:
            img = self.transform(img)
        return img, label

def get_datasets():
    PARAMS = Params()
    
    # 定义数据变换
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(PARAMS.img_size,scale=(0.7,1.0),ratio=(0.8, 1.2)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.RandomGrayscale(p=0.1),
        transforms.RandomApply([transforms.GaussianBlur(kernel_size=3)],p=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    test_transform = transforms.Compose([
        transforms.Resize((PARAMS.img_size, PARAMS.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # 创建原始数据集（不带变换）
    org_dataset = tv.datasets.ImageFolder(root=PARAMS.datasets_dir, transform=None)
    
    # 获取所有样本的索引和标签
    indices = list(range(len(org_dataset)))
    labels = [label for _, label in org_dataset]
    
    # 使用分层抽样划分训练集和测试集（保持类别比例）
    train_indices, test_indices = train_test_split(
        indices,
        test_size=0.2,
        stratify=labels
    )
    
    # 创建训练集和测试集
    train_dataset = TransformedSubset(org_dataset, train_indices, transform=train_transform)
    test_dataset = TransformedSubset(org_dataset, test_indices, transform=test_transform)
    org_dataset = TransformedSubset(org_dataset, indices, transform=test_transform)
    
    return train_dataset, test_dataset,org_dataset