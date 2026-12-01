import h5py as h5
import numpy as np
import warnings
warnings.filterwarnings('error', category=RuntimeWarning)
# torch related
import torch
from torch.utils.data import Dataset
from utils.utils      import load_txt,load_json

import logging
import time

logger = logging.getLogger(__name__)
### Custom Dataset ###
class SequentialDataset(Dataset):
    def __init__(self, file_paths, transform=None):
        """
        Arguments:
        file_paths ([str]): Paths to the hdf5 files.
        transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.file_paths = file_paths
        self.transform = transform
        self.data_loading_time = 0
        self.data_idx_finding_time = 0
        self.data_transform_time   = 0
    
    def __len__(self):
        # Lazily compute the total length
        if not hasattr(self, '_total_len'):
            self._total_len = sum(self.get_file_length(file_path) for file_path in self.file_paths)
        return self._total_len

    def get_file_length(self, file_path):
        with h5.File(file_path, 'r') as hdf5_file:
            intensity = hdf5_file['output']
            return intensity.shape[0]

    def __getitem__(self, idx):
        # start timing
        start_time = time.time()
        file_idx, file_local_idx = self.find_file_index(idx)
        
        self.data_idx_finding_time += time.time() - start_time

        start_time1 = time.time()
        # Load the specific data from the file
        with h5.File(self.file_paths[file_idx], 'r') as hdf5_file:
            x = np.array(hdf5_file['input'][file_local_idx], dtype=np.float32)
            y = np.array(hdf5_file['output'][file_local_idx], dtype=np.float32)

        self.data_loading_time += time.time() - start_time1

        start_time = time.time()
        if self.transform:
            xt,yt = self.transform(x, y)
        else: 
            xt = x
            yt = y
            # yt = np.transpose(yt,(2,0,1))
            # yt = yt[np.newaxis,:,:,:]
        # end timing
        self.data_transform_time += time.time() - start_time
        # convert to tensor
        xt = torch.tensor(xt,dtype=torch.float32)
        yt = torch.tensor(yt,dtype=torch.float32)

        # write in log
        # logger.info(f"Data loading time for index {idx}: {load_time} seconds")
        return xt, yt

    def find_file_index(self, global_idx):
        running_total = 0
        for file_idx, file_path in enumerate(self.file_paths):
            file_length = self.get_file_length(file_path)
            if running_total + file_length > global_idx:
                return file_idx, global_idx - running_total
            running_total += file_length
        raise IndexError("Index out of range")

class ChunkLoadingDataset(Dataset):
    def __init__(self, file_list_path, mini_batch_size=128):
        """
        Args:
            file_list (list): List of file paths where data is stored.
            mini_batch_size (int): The size of the mini-batches for each loaded chunk.
            transform (callable, optional): Optional transform to be applied on a sample.
        """
        self.file_list = load_txt(file_list_path)[:1]# List of chunked file paths (e.g., ['batch_0.hdf5', 'batch_1.hdf5', ...])
        self.mini_batch_size = mini_batch_size
        # Store the number of samples in each file

        self.file_lengths = []
        for file_path in self.file_list:
            with h5.File(file_path, 'r') as f:
                self.file_lengths.append(f['coemunet_input'][:10].shape[0])

        # Calculate cumulative number of samples (for indexing)
        self.cumulative_file_lengths = np.cumsum(self.file_lengths)

    def __len__(self):
        total_samples = sum(self.file_lengths)
        # Calculate the total number of mini-batches, including partial batches
        num_batches = (total_samples + self.mini_batch_size - 1) // self.mini_batch_size
        return num_batches  # Total mini-batches available
    def __getitem__(self, idx):
        # Figure out which file and which batch inside the file corresponds to the index
        # file_idx = idx // (10000 // self.mini_batch_size)  # Assuming 1000 samples per file
        # mini_batch_idx = idx % (10000 // self.mini_batch_size)
        global_sample_idx = idx * self.mini_batch_size
        file_idx = np.searchsorted(self.cumulative_file_lengths, global_sample_idx, side='right')
        # Adjust the index relative to the file
        if file_idx == 0:
            mini_batch_idx = global_sample_idx
        else:
            mini_batch_idx = global_sample_idx - self.cumulative_file_lengths[file_idx - 1]
        file_path = self.file_list[file_idx]
        with h5.File(file_path, 'r') as f:
            start_idx = mini_batch_idx
            end_idx = min(start_idx + self.mini_batch_size, f['coemunet_input'].shape[0])
            input_data = f['coemunet_input'][start_idx:end_idx]
            output_data = f['output'][start_idx:end_idx,-2:-1]

        input_tensor = torch.tensor(input_data, dtype=torch.float32)
        output_tensor = torch.tensor(output_data, dtype=torch.float32)
       
        return input_tensor, output_tensor,file_idx
    
class MultiEpochsDataLoader(torch.utils.data.DataLoader):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._DataLoader__initialized = False
        self.batch_sampler = _RepeatSampler(self.batch_sampler)
        self._DataLoader__initialized = True
        self.iterator = super().__iter__()

    def __len__(self):
        return len(self.batch_sampler.sampler)

    def __iter__(self):
        for i in range(len(self)):
            yield next(self.iterator)


class _RepeatSampler(object):
    """ Sampler that repeats forever.

    Args:
        sampler (Sampler)
    """

    def __init__(self, sampler):
        self.sampler = sampler

    def __iter__(self):
        while True:
            yield from iter(self.sampler)

