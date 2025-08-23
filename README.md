# 基于CNN实现麻雀的小颗粒度分类项目

## 1、项目简介

### 1.1 项目名称

​		基于CNN实现麻雀的小颗粒度分类。

### 1.2 项目简介

​		该项目旨在通过卷积神经网络（CNN）实现麻雀的小颗粒度分类，主要针对麻雀的不同种类进行细粒度的视觉识别与分类。麻雀种类繁多，且外形差异较小，因此传统的图像分类方法难以满足精确识别的需求。通过引入深度学习中的CNN模型，本项目将构建一个专门用于麻雀细粒度分类的网络架构，充分利用卷积层的局部特征提取能力以及深层网络的高阶特征融合能力。项目将包括数据预处理、特征提取、模型训练与评估等步骤，使用麻雀图像数据集进行模型训练，并通过精细的特征学习提升分类精度。此外，项目还将探索数据增强、迁移学习等技术手段，以提高模型的泛化能力和鲁棒性，最终实现高精度的小颗粒度麻雀分类。

项目结构如下：

![image-20250820205521013](https://myfirstjava.oss-cn-beijing.aliyuncs.com/MarkDown/typora-user-images/image-20250820205521013.png)

其中CBAM为注意力模块，datasets为数据集加载模块，model为模型定义模块，run为训练评估模块，main为程序入口，params为超参数模块。

## 2、数据

### 2.1 数据来源

本项目所采用的数据集来源为[CUB200-2011](https://www.kaggle.com/datasets/mohamedihebhergli/assignment-3-cub200-2011)中的所有麻雀图片，共计21种，一共1244张图片。具体种类如下：

![image-20250820194347032](https://myfirstjava.oss-cn-beijing.aliyuncs.com/MarkDown/typora-user-images/image-20250820194347032.png)

图片预览：

![image-20250820194558180](https://myfirstjava.oss-cn-beijing.aliyuncs.com/MarkDown/typora-user-images/image-20250820194558180.png)

### 2.2 数据增强

在训练集与测试集上使用了不同的数据增强操作，提升模型的泛化能力和鲁棒性。

```python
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
```



### 2.3 数据分割

![image-20250820200119318](https://myfirstjava.oss-cn-beijing.aliyuncs.com/MarkDown/typora-user-images/image-20250820200119318.png)

由于原始数据集未划分为训练和测试两个文件，故在此手动分割。

```python
class TransformedSubset(Dataset):
    def __init__(self, dataset, indices, transform=None):
        self.dataset = dataset
        self.indices = indices
        self.transform = transform
        
    def __len__(self):
        return len(self.indices)
        
    def __getitem__(self, idx):
        img, label = self.dataset[self.indices[idx]]
        if self.transform:
            img = self.transform(img)
        return img, label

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
```



## 3. 神经网络

本模型基于ResNet50构建，并替换其分类头。

```python
class BaseNet(nn.Module):
    # 使用resnet50
    def __init__(self, num_classes=21):
        super().__init__()
        self.resnet50 = models.resnet50(pretrained=True)
        # 去掉原有的全连接层
        self.resnet50.fc = nn.Identity()
        self.classifier = nn.Linear(2048, num_classes)

    def forward(self, x):
        x = self.resnet50(x)
        x = self.classifier(x)
        return x
```

## 4. 模型训练

### 4.1 训练参数

将训练参数封装到类中，并单独列成一个文件，实现参数与代码的解耦。

```
class Params:
    lr = 0.01  					# 学习率
    batch_size = 8  			# batch大小
    datasets_dir = "./datasets/images" # 数据集目录
    img_size = 224  			# 图像尺寸
    use_gpu = True  			# 是否使用GPU
    num_workers = 8  			# 并行线程数
    num_classes = 21  			# 分类类别数
    epochs = 150  				# 总训练轮数
    output_dir = "./output"  	# 输出目录
    log_file = "./output/Log.log" # 输出信息到日志目录
    is_print = False 			# 是否在命令行输出信息
    continue_training = True 	# 是否继续训练
```

### 4.2 损失函数

采用交叉熵损失函数

`criterion=nn.CrossEntropyLoss()`

### 4.3 优化器

使用优化后的动量优化器

`optimizer=optim.AdamW(model.parameters(),lr=PARAMS.lr,weight_decay=1e-5)`

### 4.4 训练过程可视化

使用tensorBoard做训练过程的可视化。

| ![image-20250821164443370](https://myfirstjava.oss-cn-beijing.aliyuncs.com/MarkDown/typora-user-images/image-20250821164443370.png) | <img src="https://myfirstjava.oss-cn-beijing.aliyuncs.com/MarkDown/typora-user-images/image-20250821164555678.png" alt="image-20250821164555678" style="zoom:100%;" /> |
| :----------------------------------------------------------: | :----------------------------------------------------------: |
|                         准确率走势图                         |                         损失率走势图                         |
| ![image-20250821164644163](https://myfirstjava.oss-cn-beijing.aliyuncs.com/MarkDown/typora-user-images/image-20250821164644163.png) | ![image-20250821164818502](https://myfirstjava.oss-cn-beijing.aliyuncs.com/MarkDown/typora-user-images/image-20250821164818502.png) |
|                         数据增强效果                         |                         数据增强效果                         |

网络结构：

![image-20250821085937948](https://myfirstjava.oss-cn-beijing.aliyuncs.com/MarkDown/typora-user-images/image-20250821085937948.png)![image-20250821090033507](https://myfirstjava.oss-cn-beijing.aliyuncs.com/MarkDown/typora-user-images/image-20250821090033507.png)

## 5. 模型验证

使用模型的测试集进行验证，以检验模型的鲁棒性和泛化能力

### 5.1 验证过程数据化

<img src="https://myfirstjava.oss-cn-beijing.aliyuncs.com/MarkDown/typora-user-images/image-20250821163756127.png" style="zoom:100%;" />

### 5.2 指标报表

| 指标     | 数值               |
| -------- | ------------------ |
| 精确度   | 0.9558232931726908 |
| 精确度   | 0.9590092447235304 |
| 召回率   | 0.9563492063492065 |
| F1-score | 0.9564405160057334 |

<img src= https://myfirstjava.oss-cn-beijing.aliyuncs.com/MarkDown/typora-user-images/image-20250821162841603.png style='zoom:70%'>

### 5.3 混淆矩阵

可视化

| ![image-20250821162749617](https://myfirstjava.oss-cn-beijing.aliyuncs.com/MarkDown/typora-user-images/image-20250821162749617.png) |
| :----------------------------------------------------------: |
|                        混淆矩阵可视化                        |



## 6. 模型优化

使用原生的ResNet50时，不做TTA时，在测试集上正确率只有30%到40%。

### 6.1 优化部分

添加了CBAM注意力模块。

```python
class BaseNet(nn.Module):
    # 使用resnet50
    def __init__(self, num_classes=21):
        super().__init__()
        self.resnet50 = models.resnet50(pretrained=True)
        self.resnet50.fc = nn.Identity()
        # 添加 CBAM 注意力模块
        self.cbam3 = CBAM(in_planes=1024)
        self.cbam4 = CBAM(in_planes=2048)
        self.classifier = nn.Linear(2048, num_classes)

    def forward(self, x):
        x = self.resnet50.conv1(x)
        x = self.resnet50.bn1(x)
        x = self.resnet50.relu(x)
        x = self.resnet50.maxpool(x)

        x = self.resnet50.layer1(x)
        x = self.resnet50.layer2(x)
        x = self.resnet50.layer3(x)
        x = self.cbam3(x)
        x = self.resnet50.layer4(x)
        x = self.cbam4(x)

        x = self.resnet50.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x
```

冻结了部分层级的参数。

```python
def _freeze_(self):
    # 冻结layer2及以上的参数
    for name, param in self.model.named_parameters():
    	if 'classifier' in name or 'cbam4' in name or 'cbam3' in name:
        	param.requires_grad = True
        else:
        	param.requires_grad = False
    for param in self.model.resnet50.layer4.parameters():
        param.requires_grad = True
    for param in self.model.resnet50.layer3.parameters():
        param.requires_grad = True
```

 可以不在控制台输出信息，而将信息固定写入日志文件中。

```
# 创建日志文件
with open(PARAMS.log_file, 'w+') as f:
	
	……
	
	
	# 记录日志
    line=f"批次：{epoch+1},训练损失：{train_loss:.4f},训练准确率：{train_acc:.2f},测试损失：{val_loss:.4f},测试准确率：{val_acc:.2f}\n"
    f.write(line)
```



### 6.2 继续训练

为网络添加了继续训练的功能。

```python
def continue_training(self, model_path):
    self.model.load_state_dict(torch.load(model_path))
    self._freeze_()
```

训练过程中，保存效果最好的模型。

```python
# 保存最佳模型
if val_acc > best_val_acc:
	best_val_acc = val_acc
	torch.save(model.state_dict(), os.path.join(PARAMS.output_dir, "best_model.pth"))
	f.write(f"保存最高准确率模型: {val_acc:.2f}%\n")
	if PARAMS.is_print:
		print(f"保存最高准确率模型: {val_acc:.2f}%")
```

训练结束后，保存模型参数。

```python
# 保存最后一次模型参数
torch.save(model.state_dict(), os.path.join(PARAMS.output_dir, 'checkpoint.pth'))
```

### 6.3 预训练和迁移学习

```python
# 将pretrained=True设定为True以使用预先训练好的参数
self.resnet50 = models.resnet50(pretrained=True)
```

经过以上修改，模型能够在测试集的准确率达到70%以上。

## 7. 模型应用

推理工作

### 7.1 图片预处理

使用opencv加载图像

```python
# 使用opencv读取图片
img_1=cv2.imread("./verify_data/1.webp")
img_2=cv2.imread("./verify_data/2.webp")
img_1=cv2.resize(img_1, (224, 224))
img_2=cv2.resize(img_2, (224, 224))
np_1=cv2.cvtColor(img_1,cv2.COLOR_BGR2RGB)
np_2=cv2.cvtColor(img_2,cv2.COLOR_BGR2RGB)

# 转换为tensor
trans=transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])
data_1=trans(np_1).unsqueeze(0)
data_2=trans(np_2).unsqueeze(0)
```

### 7.2 模型推理

对从互联网上获得的图片进行推理

```python
# 模型加载
model=MyNet()
filepath=os.path.join('./output',"best_model_70.pth")
model.load_state_dict(torch.load(filepath,map_location=torch.device("cpu")))
model.eval()

pred_1=torch.softmax(model(data_1),dim=1).detach().numpy()
pred_2=torch.softmax(model(data_2),dim=1).detach().numpy()

# 类别名称及其编号
target_dict={}
with open("./datasets/classes.txt","r") as f:
    while True:
        line=f.readline()
        if not line:
            break
        line=line.strip().split()
        target_dict[line[0]]=line[1]

res_1=target_dict[str(np.argmax(pred_1,axis=1)[0]+1)]
res_2=target_dict[str(np.argmax(pred_2,axis=1)[0]+1)]
```

### 7.3 类别显示

```python
cv2.imshow(res_1,img_1)
cv2.imshow(res_2,img_2)
```

![image-20250821183114166](https://myfirstjava.oss-cn-beijing.aliyuncs.com/MarkDown/typora-user-images/image-20250821183114166.png)

## 8. 模型移植

使用ONNX

### 8.1 导出ONNX

```python
def export():
    model=MyNet()
    onnx_path=os.path.join("./output","model.onnx")
    torch.onnx.export(model,torch.randn(1,3,224,224),onnx_path,input_names=["input"],output_names=["output"])
```



<img src=C:\Users\20380\OneDrive\图片\屏幕快照\model.onnx.png style='zoom:50%'>



### 8.2 使用ONNX推理

```python
import cv2
import onnx
import onnxruntime as ort
from torchvision import transforms

def imgread(img_path):
    trans=transforms.Compose([
        transforms.ToTensor(),
        transforms.Resize((224,224)),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    img = cv2.imread(img_path)
    # 转换成RGB
    imgdata = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    imgdata = trans(imgdata)
    imgdata = imgdata.unsqueeze(0).numpy()
    return imgdata,img

# 使用onnx进行推理
def detect():
    onnx_path=os.path.join("./output","model.onnx")
    model = ort.InferenceSession(onnx_path,providers=["CPUExecutionProvider"])
    imgdata,orgimg=imgread("./verify_data/3.webp")
    output=model.run(None,{"input":imgdata})
    class_name=[
        "Baird_Sparrow",
        "Black_throated_Sparrow",
        "Brewer_Sparrow",
        "Chipping_Sparrow",
        "Clay_colored_Sparrow",
        "House_Sparrow",
        "Field_Sparrow",
        "Fox_Sparrow",
        "Grasshopper_Sparrow",
        "Harris_Sparrow",
        "Henslow_Sparrow",
        "Le_Conte_Sparrow",
        "Lincoln_Sparrow",
        "Nelson_Sharp_tailed_Sparrow",
        "Savannah_Sparrow",
        "Seaside_Sparrow",
        "Song_Sparrow",
        "Tree_Sparrow",
        "Vesper_Sparrow",
        "White_crowned_Sparrow",
        "White_throated_Sparrow"]
    res=class_name[np.argmax(output[0])]
    print(res)
    cv2.imshow(res, orgimg)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__=="__main__":
    detect()

```

推理结果：

![image-20250821190157480](https://myfirstjava.oss-cn-beijing.aliyuncs.com/MarkDown/typora-user-images/image-20250821190157480.png)

![image-20250821190044542](https://myfirstjava.oss-cn-beijing.aliyuncs.com/MarkDown/typora-user-images/image-20250821190044542.png)

## 9. 项目总结

### 9.1 问题及解决办法

#### **数据收集**

- 问题：由于该小颗粒度分类任务较为冷门，难以找到符合要求的公开数据集。
- 解决方案：先寻找鸟类数据集，查看是否包含麻雀数据，再查看是否对麻雀分类到细颗粒度。最终选择了CUB200-2011中的所有麻雀数据。

#### 数据集过小

- 问题：所收集到的数据中，麻雀种类共21种，但总共只有1244张图片，平均下来每种麻雀的数据不到60张。
- 解决方案：将较多图片划分到训练集。同时使用图像增强技术，对训练集做增强，包括裁剪旋转模糊等，而测试集不做图像增强。

#### 划分数据

- 问题：所收集到的数据并未划分测试集与训练集。
- 解决方案：由于需要对测试集与训练集分别做不同的预处理，所以先使用不带变换的`org_dataset = tv.datasets.ImageFolder(root=PARAMS.datasets_dir, transform=None)`加载所有数据，然后获取所有数据索引与标签，利用`train_test_spli`方法分层划分，划分后再使用自定义的`Dataset`加载数据并对其分别进行变换。

#### 算力不足

- 问题：由于本人使用的是不带独立显卡的轻薄本，故在难以在本地完成模型的训练。
- 解决方案：寻找各大云计算服务商，租用显卡进行训练。

#### 欠拟合过拟合

- 问题：在冻结除分类器以及注意力模块外时，模型拟合能力较差；而不作冻结时，模型极易过拟合。
- 解决方案：逐步调整冻结范围，直至找到最佳的冻结范围。

### 9.2 收获

通过完成本次基于CNN的麻雀细粒度分类项目，我获得了远超课程理论知识的宝贵实践经验与综合能力的提升，主要收获如下：

1. **全流程项目实践能力：** 本次项目让我完整地经历了一个深度学习项目的所有关键环节：从冷门数据的搜集与筛选、数据预处理与增强策略的设计、自定义数据加载器的编写，到模型的选择、改进、调试与训练，再到最终的性能评估与可视化分析。这极大地锻炼了我将理论知识应用于解决实际问题的工程化能力。
2. **对细粒度图像分类任务的深入理解：** 我深刻体会到细粒度分类与常规图像分类的差异。其核心挑战在于类间差异极小而类内差异可能很大。这要求模型必须能聚焦于局部判别性特征而非全局轮廓，从而理解了引入**CBAM（卷积块注意力模块）** 等注意力机制的必要性和有效性。
3. **迁移学习与模型优化技巧的掌握：** 在实践中，我学会了如何利用在大规模数据集上预训练的**ResNet50**模型作为 backbone，并通过**冻结部分底层权重**的方式进行迁移学习。这不仅显著加快了模型收敛速度，缓解了数据量不足的问题，也让我对网络不同层所提取的特征层次有了更直观的认识。同时，通过调整超参数、观察损失/准确率曲线来调试模型的过程，提升了我的模型优化与调参能力。
4. **解决实际问题的灵活思维：** 面对数据集过小、算力不足等现实约束，学会了灵活寻找解决方案。例如，通过非对称的数据划分和图像增强策略来最大化利用有限数据，通过寻求云计算资源来突破本地硬件瓶颈。这个过程锻炼了我的调研能力、问题分解能力和资源整合能力。
5. **代码与工具链的熟练运用：** 本项目让我更加熟练地使用**PyTorch**这一主流深度学习框架，包括自定义`Dataset`和`Transforms`、管理数据流、搭建和修改模型结构、使用与编写训练循环等。同时也提升了使用`matplotlib`、`scikit-learn`进行结果可视化以及模型评估的分析能力。

总而言之，本项目不仅巩固了我的深度学习理论基础，更让我获得了宝贵的项目实战经验，培养了我面对复杂问题时的分析、解决与创新能力，为未来从事更前沿、更复杂的AI研究与开发工作打下了坚实的基础。





