import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
import os


class MyDataSet(Dataset):
    def __init__(self, images_path, csv, transform=None, target_transform=None):
        super(MyDataSet, self).__init__()
        fp = pd.read_csv(csv)
        images = []
        labels = []
        for line in fp.iterrows():
            images.append(line[1]['image_name']+'.jpg')
            labels.append(line[1]['label'])
        self.images = images
        self.labels = labels
        self.transform = transform
        self.target_transform = target_transform
        self.images_path = images_path


    def __getitem__(self, item):
        imageName = self.images[item]
        label = self.labels[item]
        image = Image.open(os.path.join(self.images_path, imageName))
        if self.transform is not None:
            image = self.transform(image)
        return image, label


    def __len__(self):
        return len(self.images)