import torch
from torch.utils.data import Dataset

class TimeSeriesDataset(Dataset):
    def __init__(self, data, window_len=24):
        self.data = torch.from_numpy(data)
        self.window_len = window_len

    def __len__(self):
        return len(self.data) - self.window_len

    def __getitem__(self, idx):
        return self.data[idx:idx+self.window_len]
