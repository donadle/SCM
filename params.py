class Params:
    lr = 0.01  # 学习率
    batch_size = 64  # batch大小
    datasets_dir = "./datasets/images"
    img_size = 224  # 图像尺寸
    use_gpu = True  # 是否使用GPU
    num_workers = 2  # 并行线程数
    num_classes = 21  # 分类类别数
    epochs = 100  # 总训练轮数
    output_dir = "./output"  # 输出目录
    log_file = "./output/Log.log"
    is_print = True
    continue_training = True
    print_step = 1  # 输出信息间隔次数