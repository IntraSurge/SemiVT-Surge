import os
import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

# Dataset class for loading video features
class VideoFeatureDataset_Cholec80(Dataset):
    def __init__(self, feature_dir, annotation_dir, phase_to_label, split_folder, mode, transform=None):
        """
        Args:
            feature_dir (str): Path to the directory containing video feature files.
            annotation_dir (str): Path to the directory containing annotation files.
            phase_to_label (dict): Mapping of phase names to integer labels.
            split_file (str): Path to the split file containing video names for train/val/test.
            mode (str): One of 'train', 'val', 'test' to specify the dataset mode.
            transform (callable, optional): Optional transform to apply to the features.
        """
        self.feature_dir = feature_dir
        self.annotation_dir = "/projects/0/prjs0797/Cholec80/phase_annotations"
        self.phase_to_label = {'Preparation': 0, 'CalotTriangleDissection': 1, 'ClippingCutting': 2, 'GallbladderDissection': 3, 
                'GallbladderPackaging': 4, 'CleaningCoagulation': 5, 'GallbladderRetraction': 6}
        self.transform = transform
        self.mode = mode
        self.split_folder = '/projects/0/prjs0797/Cholec80/splits'

        if mode == 'train':
            split_file = os.path.join(self.split_folder, '{mode}5.split2.bundle'
                                        .format(mode=mode))
        elif mode == 'val':
            split_file = os.path.join(self.split_folder, '{mode}.split1.bundle'
                                        .format(mode=mode))
        elif mode == 'test':
            split_file = os.path.join(self.split_folder, '{mode}.split1.bundle'
                                        .format(mode=mode))
        # Load video names from the split file
        with open(split_file, 'r') as f:
            self.video_files = [line.strip().split('.')[0] for line in f if line.strip() and '.' in line]

    def __len__(self):
        return len(self.video_files)

    def __getitem__(self, idx):
        video_file = self.video_files[idx]
        video_num = video_file.split('video')[1]
        video_path = os.path.join(self.feature_dir, f"{video_file}.npy")
        # Load video features
        features = np.load(video_path)

        # Load corresponding annotations
        annotation_path = os.path.join(self.annotation_dir, f"{video_file}-phase.txt")
        with open(annotation_path, 'r') as f:
            # Skip the header line
            next(f)
            # Subsample labels by taking every 25th line
            labels = []
            for i, line in enumerate(f):
                if i % 25 == 0:
                    phase = line.strip().split('\t')[1]
                    labels.append(self.phase_to_label[phase])

        # Adjust label size to match feature size
        if len(labels) > features.shape[0]:
            labels = labels[1:features.shape[0]+1]  # Skip the first label
        

        features = torch.tensor(features, dtype=torch.float32)
        # reshape features to (C, T)
        features = features.permute(1,0)
        labels = torch.tensor(labels, dtype=torch.long)
        if self.transform:
            features = self.transform(features)

        return video_num, features, labels

if __name__ == "__main__":
    feature_dir = "/projects/0/prjs0797/Yiping/SVFormer/output/20250121_cholec80/timesformer_base/prediction/features_train_val_test"
    mode = "test"
    transform = None

    dataset = VideoFeatureDataset_Cholec80(feature_dir, mode, transform)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=True)

    for _, features, labels in dataloader:
        print(features.shape, labels.shape)