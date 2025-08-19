class Params:
    lr = 0.01  # 学习率
    batch_size = 16  # batch大小
    dropout_ratio = 0.5
    train_dir = "./data/train"  # 训练集目录
    test_dir = "./data/test"  # 测试集目录
    img_size = 224  # 图像尺寸
    use_gpu = True  # 是否使用GPU
    num_workers = 0  # 并行线程数
    num_classes = 21  # 分类类别数
    epoch = 100  # 总训练轮数
    output_dir = "./output"  # 输出目录
    print_step = 20  # 输出信息间隔次数