import torch,os
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import torchvision as tv
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from params import Params
from structure.datasets import get_datasets
from structure.model import *

def run(continue_training=True):
    PARAMS=Params()
    # 设备检测
    if PARAMS.use_gpu:
        if torch.cuda.is_available():
            print("使用GPU进行训练")
            device = torch.device("cuda")
        else:
            print("警告：没有可用的GPU，将使用CPU进行训练")
            device = torch.device("cpu")
    else:
        print("正在使用CPU进行训练")
        device = torch.device("cpu")

    # 数据加载
    train_dataset,test_dataset=get_datasets()
    train_loader=DataLoader(train_dataset,batch_size=PARAMS.batch_size,shuffle=True)
    test_loader=DataLoader(test_dataset,batch_size=PARAMS.batch_size,shuffle=False)
    # 模型加载
    model=MyNet(num_classes=PARAMS.num_classes)
    if continue_training:
        model.continue_training(os.path.join(PARAMS.output_dir, "best_model.pth"))
    model.to(device)
    # 损失函数
    criterion=nn.CrossEntropyLoss()
    # 优化器
    optimizer=optim.AdamW(model.parameters(),lr=PARAMS.lr,weight_decay=1e-5)

    # 记录训练过程
    train_losses, train_accs = [], []
    val_losses, val_accs = [], []
    
    best_val_acc = 0.0
    
    # 可视化操作
    writer=SummaryWriter()

    # 创建日志文件
    with open(PARAMS.log_file, 'w+') as f:
        # 训练
        for epoch in range(PARAMS.epochs):
            f.write('*'*16+f"Epoch {epoch+1}/{PARAMS.epochs}"+'*'*16+'\n')
            model.train()
            running_loss = 0.0
            correct = 0
            total = 0

            for i, (images, labels) in enumerate(train_loader):
                images,labels=images.to(device),labels.to(device)
                # 前向传播
                outputs=model(images)
                loss=criterion(outputs,labels)
                # 反向传播和优化
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                # 统计
                total += labels.size(0)
                running_loss += loss.item()
                correct += (outputs.argmax(1) == labels).sum().item()

            # 计算训练指标
            train_loss = running_loss / total
            train_acc = 100. * correct / total
            train_losses.append(train_loss)
            train_accs.append(train_acc)

            # 测试
            val_loss, val_acc = valuate(model, test_loader, criterion,device)
            val_losses.append(val_loss)
            val_accs.append(val_acc)

            # 可视化操作
            writer.add_scalar("Train/Loss", train_loss, epoch)
            writer.add_scalar("Train/Acc", train_acc, epoch)
            writer.add_scalar("Val/Loss", val_loss, epoch)
            writer.add_scalar("Val/Acc", val_acc, epoch)
            
            # 保存最佳模型
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(model.state_dict(), os.path.join(PARAMS.output_dir, "best_model.pth"))
                f.write(f"保存最高准确率模型: {val_acc:.2f}%\n")
                if PARAMS.is_print:
                    print(f"保存最高准确率模型: {val_acc:.2f}%")
            
            # 打印
            if PARAMS.is_print:
                print(f"Epoch [{epoch+1}/{PARAMS.epochs}], Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")

            # 记录日志
            line=f"批次：{epoch+1},训练损失：{train_loss:.4f},训练准确率：{train_acc:.2f},测试损失：{val_loss:.4f},测试准确率：{val_acc:.2f}\n"
            f.write(line)

        # 查看所用图片
        img_grid = tv.utils.make_grid(images)
        writer.add_image(f"r_m_{epoch}_{i * 100}", img_grid, epoch * len(train_loader) + i)

        # 保存模型结构到tensorboard
        writer.add_graph(model, torch.randn(1, 3, PARAMS.img_size, PARAMS.img_size).to(device))

        # 获取模型参数并记录
        params = model.named_parameters()
        for name, param in params:
            writer.add_histogram(f"{name}_{i}", param.clone().cpu().data.numpy(), epoch)

        return model

def valuate(model, test_loader, criterion,device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    loss = running_loss / len(test_loader.dataset)
    acc = 100. * correct / total
    return loss, acc
