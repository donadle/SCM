import os,cv2,torch
from structure.datasets import get_datasets
import numpy as np
import matplotlib.pyplot as plt
from structure.run import *
import params

# 使用示例
if __name__ == "__main__":
    PARAMS = params.Params()
    # 查看输出目录是否存在
    if not os.path.exists(PARAMS.output_dir):
        os.makedirs(PARAMS.output_dir)
    model = run(PARAMS.continue_training)
    # 保存最后一次模型参数
    torch.save(model.state_dict(), os.path.join(PARAMS.output_dir, 'last.pth'))
    