import torch,os
import torch.nn as nn
import torch.optim as optim
import torchvision as tv
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from params import Params
from structure.datasets import get_datasets
from structure.model import EfficientNetV2Finetuned

def run():
    PARAMS=Params()
    train_dataset,test_dataset=get_datasets()