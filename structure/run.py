import torch,os
import torchvision as tv
from torch import optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from params import *
from structure.model import *
from structure.datasets import get_data_loader
from torch.utils.tensorboard import SummaryWriter
import pandas as pd

PARAMS = Params()

def get_device():
    if PARAMS.use_gpu:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        if device.type == 'cuda':
            print('Using GPU')
        else:
            print('GPU not available, using CPU')
    else:
        print('Using CPU')
    if not os.path.exists(PARAMS.output_dir):
        os.makedirs(PARAMS.output_dir)
    return device

def run():
    device=get_device()
    writer=SummaryWriter()
    train_loader, test_loader = get_data_loader()
    train_size = len(train_loader.dataset)
    test_size = len(test_loader.dataset)
    print('训练数据集长度:', train_size,"测试数据集长度:", test_size)

    model=MyNet().get_model().to(device)
    # 损失函数
    criterion = nn.CrossEntropyLoss()
    # 优化器
    optimizer = optim.AdamW(model.parameters(), lr=PARAMS.lr,weight_decay=1e-4,betas=(0.9,0.999),eps=1e-8)
    # 学习率调度器
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    # 记录最优
    best_accuracy = 0
    for i in range(PARAMS.epoch):
        current_epoch = i + 1
        print("--------第%d轮开始--------" % (current_epoch))
        # 训练步骤开始
        train_accuracy = 0
        train_counter = 0  # 记录当前epoch的训练次数
        model.train()  # 进入训练模式
        for data in train_loader:
            imgs, labels = data  # 分离标签和数据
            imgs = imgs.to(device)  # 导入cpu或gpu
            labels = labels.to(device)

            # 训练模型
            optimizer.zero_grad()  # 梯度清零
            outputs = model(imgs)  # 前向传播
            error = criterion(outputs, labels)  # 计算损失
            error.backward()  # 反向传播计算梯度
            optimizer.step()  # 更新参数

            # 计算准确度
            train_counter += 1
            accuracy = (outputs.argmax(1) == labels).sum()  # 计算训练准确率
            train_accuracy += accuracy
            if train_counter % PARAMS.print_step == 0:
                print(
                    "【%d/%d轮】第%d次训练，loss: %.4f"
                    % (current_epoch, PARAMS.epoch, train_counter, error.item())
                )
        writer.add_scalar('Accuracy/train', train_accuracy/train_size, i)
        print("当前训练集上的准确率：%.2f%%" % (train_accuracy / train_size * 100))
    
        # 测试步骤开始
        test_accuracy = 0
        model.eval()  # 进入评估模式
        for data in test_loader:
            imgs, labels = data
            imgs = imgs.to(device)
            labels = labels.to(device)
            outputs = model(imgs)
            accuracy = (outputs.argmax(1) == labels).sum()  # 计算测试准确率
            test_accuracy += accuracy
        print(
            "\033[1;31m当前测试集上的准确率：%.2f%%\033[0m"
            % (test_accuracy / test_size * 100)
        )
        # 学习率调度
        scheduler.step(test_accuracy)
        writer.add_scalar('Accuracy/test', test_accuracy/test_size, i)
        # 保存模型
        if test_accuracy > best_accuracy:
            best_accuracy = test_accuracy
            torch.save(model, PARAMS.output_dir + "/model_best.pth")
            print("最优模型已更新")

    # 保存最后一次
    torch.save(model, PARAMS.output_dir + "/model_last.pth")
    print("最后一次训练的模型已保存")