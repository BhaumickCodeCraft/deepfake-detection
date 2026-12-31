from torchvision import datasets, transforms
from torch.utils.data import DataLoader


def loader(folder, size, batch=64, shuffle=False):
    tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                             transforms.Normalize([0.5] * 3, [0.5] * 3)])
    ds = datasets.ImageFolder(folder, tf)  # classes: fake=0, real=1
    return DataLoader(ds, batch_size=batch, shuffle=shuffle, num_workers=2)
