import torchvision as tv
import torch
from params import *

def get_data_loader():
    PARAMS = Params()
    train_transform = tv.transforms.Compose([
        tv.transforms.Resize((PARAMS.img_size, PARAMS.img_size)),
        tv.transforms.RandomHorizontalFlip(),
        tv.transforms.RandomCrop((PARAMS.img_size, PARAMS.img_size)),
        tv.transforms.RandomRotation((-30, 30)),
        tv.transforms.ToTensor(),
        tv.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    ])
    test_transform = tv.transforms.Compose([
        tv.transforms.Resize((PARAMS.img_size, PARAMS.img_size)),
        tv.transforms.ToTensor(),
        tv.transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    train_dataset = tv.datasets.ImageFolder(PARAMS.train_dir, transform=train_transform)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=PARAMS.batch_size, shuffle=True, num_workers=PARAMS.num_workers)
    test_dataset = tv.datasets.ImageFolder(PARAMS.test_dir, transform=test_transform)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=PARAMS.batch_size, shuffle=False, num_workers=PARAMS.num_workers)

    return train_loader, test_loader