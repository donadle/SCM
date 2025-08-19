import torchvision.models as models
import torch.nn as nn
import torch,os

class MyNet():
    def get_model(self):
        model = models.efficientnet_b3(pretrained=True)

        # 获取参数
        path=r'D:\20380\pyproject\classicmodels\hub\checkpoints'
        org_weight = torch.load(os.path.join(path,'efficientnet_b3_rwightman-b3899882.pth'))

        # 删除不必要参数
        org_weight.pop('classifier.1.weight')
        org_weight.pop('classifier.1.bias')

        # 替换分类头（21类麻雀）
        num_ftrs = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(num_ftrs, 21) 

        # 加载参数
        load_result=model.load_state_dict(org_weight,strict=False)
        print("未初始化参数:", load_result.missing_keys)
        print("未使用参数:", load_result.unexpected_keys)
        
        return model