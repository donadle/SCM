import torch,os
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F
from torch.cuda.amp import autocast

from structure.CBAM import * 

class BaseNet(nn.Module):
    # 使用resnet50
    def __init__(self, num_classes=21):
        super().__init__()
        self.resnet50 = models.resnet50(pretrained=True)
        self.resnet50.fc = nn.Identity()
        # 添加 CBAM 注意力模块
        self.cbam1 = CBAM(in_planes=256)
        self.cbam2 = CBAM(in_planes=512)
        self.cbam3 = CBAM(in_planes=1024)
        self.cbam4 = CBAM(in_planes=2048)
        self.classifier = nn.Linear(2048, num_classes)

    def forward(self, x):
        x = self.resnet50.conv1(x)
        x = self.resnet50.bn1(x)
        x = self.resnet50.relu(x)
        x = self.resnet50.maxpool(x)

        x = self.resnet50.layer1(x)
        # x = self.cbam1(x)
        x = self.resnet50.layer2(x)
        # x = self.cbam2(x)
        x = self.resnet50.layer3(x)
        x = self.cbam3(x)
        x = self.resnet50.layer4(x)
        x = self.cbam4(x)

        x = self.resnet50.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
    
class MyNet(nn.Module):
    def __init__(self, num_classes=21):
        super().__init__()
        # 内层结构
        self.model = BaseNet(num_classes)
        # 冻结层
        self._freeze_()
    
    def forward(self, x):
        return self.model(x)
    
    def _freeze_(self):
        for name, param in self.model.named_parameters():
            if 'classifier' in name or 'cbam4' in name or 'cbam3' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
        for param in self.model.resnet50.layer4.parameters():
            param.requires_grad = True
        for param in self.model.resnet50.layer3.parameters():
            param.requires_grad = True

    def continue_training(self, model_path):
        self.model.load_state_dict(torch.load(model_path))
        self._freeze_()


