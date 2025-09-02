import torch
from torch.utils.data import Dataset

class DatasetSplit(Dataset):
    """
    一个通用的数据集包装器，用于从一个大的数据集中为客户端切分出其专属的数据子集。
    """
    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = [int(i) for i in idxs]

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        image, label = self.dataset[self.idxs[item]]
        return image, label