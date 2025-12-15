import torch.utils.data as data
import numpy as np
from PIL import Image
import os
import torch
import torchvision.transforms as transforms
import h5py


def get_data_loader(root_dir, mode, dataset_mode='tdrive'):
    if dataset_mode == 'pickle':
        dataset = H5TrajDataset(root_dir, mode)
    else:
        dataset = TrajDataset(os.path.join(root_dir, mode))
        
    dl = data.DataLoader(dataset, shuffle=(mode == 'train'), batch_size=4, num_workers=0)
    return dl

class H5TrajDataset(data.Dataset):
    def __init__(self, root_dir, mode):
        super(H5TrajDataset, self).__init__()
        self.file_path = os.path.join(root_dir, f'{mode}.h5')
        self.h5_file = None
        self.spatial_view = None
        self.transition_view = None
        self.centerline = None
        self.region = None
        
        # Open to get length
        if os.path.exists(self.file_path):
            with h5py.File(self.file_path, 'r') as f:
                self.length = len(f['spatial_view'])
        else:
            self.length = 0
            print(f"Warning: {self.file_path} not found.")

    def __getitem__(self, index):
        if self.h5_file is None:
             self.h5_file = h5py.File(self.file_path, 'r')
             self.spatial_view = self.h5_file['spatial_view']
             self.transition_view = self.h5_file['transition_view']
             self.centerline = self.h5_file['centerline']
             self.region = self.h5_file['region']
             # Check for image_names
             if 'image_names' in self.h5_file:
                 self.image_names = self.h5_file['image_names']
             else:
                 self.image_names = None
             
        spatial_view = torch.from_numpy(self.spatial_view[index]).float()
        transition_view = torch.from_numpy(self.transition_view[index]).float()
        centerline = torch.from_numpy(self.centerline[index]).float().unsqueeze(0) / 255.0
        region = torch.from_numpy(self.region[index]).float().unsqueeze(0) / 255.0
        
        img_path = str(index)
        if self.image_names is not None:
            # Decode bytes to string
            img_path = self.image_names[index].decode('utf-8')
        
        return {
            'img_path': img_path,
            'spatial_view': spatial_view, 
            'transition_view': transition_view.unsqueeze(0), # Add channel dim if needed?
            'centerline': centerline, 
            'region': region
        }

    def __len__(self):
        return self.length


class TrajDataset(data.Dataset):
    def __init__(self, data_path):
        super(TrajDataset, self).__init__()
        self.img_paths = [os.path.join(data_path, filename) for filename in os.listdir(data_path)
                          if filename.endswith('.png')]

    def __getitem__(self, index):
        img_path = self.img_paths[index]
        img = Image.open(img_path).convert('L')
        speed = np.load(img_path.replace('.png', '_speed.npy'))
        direction = np.load(img_path.replace('.png', '_direction.npy'))
        transition_view = np.load(img_path.replace('.png', '_transition.npy')).astype('float32')

        transition_view[transition_view > 0] = 1.0
        transition_view = torch.from_numpy(transition_view)

        w, h = img.size
        unit_w = int(w / 4)
        point_img = img.crop((0, 0, unit_w, h))
        line_img = img.crop((unit_w, 0, unit_w * 2, h))
        centerline_img = img.crop((unit_w * 2, 0, unit_w * 3, h))
        region_img = img.crop((unit_w * 3, 0, unit_w * 4, h))

        # normalization & to torch data structure
        spatial_features = []
        img_transform = transforms.ToTensor()
        spatial_features.append(img_transform(point_img))
        line_img = img_transform(line_img)
        spatial_features.append(line_img)
        speed = torch.from_numpy(((speed / 34 - 0.5) * 2.0).astype('float32'))
        spatial_features.append(speed.permute(2, 0, 1))
        direction = direction.astype('float32')
        summed = np.sum(direction, axis=2, keepdims=True)
        direction = torch.from_numpy(np.divide(direction, summed, out=np.zeros_like(direction), where=summed != 0))
        for i in range(direction.shape[2]):
            spatial_features.append(direction[:, :, i:i+1].permute(2, 0, 1))
        spatial_view = torch.cat(tuple(spatial_features), 0)
        centerline_img = img_transform(centerline_img)
        region_img = img_transform(region_img)

        return {
            'img_path': img_path,
            'spatial_view': spatial_view, 'transition_view': transition_view,
            'centerline': centerline_img, 'region': region_img
        }

    def __len__(self):
        return len(self.img_paths)
