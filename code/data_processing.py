import numpy as np
import cv2
import matplotlib.pyplot as plt
import os
from PIL import Image, ImageEnhance 
import random
import torch
from torchvision import transforms as T, datasets
from torch.utils.data import DataLoader
np.random.seed(7406)

### Scratch file for experimenting with data image processing approaches
 
def augment_image(image):
    image = Image.fromarray(np.uint8(image))
    image = ImageEnhance.Brightness(image).enhance(random.uniform(0.8, 1.2))  # Random brightness
    image = ImageEnhance.Contrast(image).enhance(random.uniform(0.8, 1.2))  # Random contrast
    image = np.array(image) / 255.0  # Normalize pixel values to [0, 1]
    return image

def read_xy_from_dir(img_dir, size):

    X=[]
    Y_raw=[]
    for path in os.scandir(img_dir):
        if path.is_dir():
            # print(path.name)
            for f in os.scandir(f'{img_dir}/{path.name}'):
                # print(f.name)
                Y_raw.append(path.name)
                im = cv2.imread(f'{img_dir}/{path.name}/{f.name}', cv2.IMREAD_GRAYSCALE)
                im = cv2.resize(im, (size, size))
                # im = im / 255.0
                # im = transforms(im)

                X.append(im)

    X = np.asarray(X)
    Y = [{path: i for i,path in enumerate(os.listdir(img_dir))}[i] for i in Y_raw]

    return X, Y


# Define transforms (grayscale for MRI)
transform = T.Compose([
    T.Grayscale(num_output_channels=1),
    T.Resize((256, 256)),
    T.ToTensor(),
    T.Normalize(mean=[0.1797], std=[0.1727]),
])

# Create datasets
train_dataset = datasets.ImageFolder(root='data/Training', transform=transform)
test_dataset = datasets.ImageFolder(root='data/Testing', transform=transform)

# Create dataloaders
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)


# train_features, train_labels = next(iter(train_loader))

# means = []
# stds = []
# for img in train_loader:
#     img_x = img[0]
#     for i in range(32):
#         means.append(torch.mean(img_x[i].float()))
#         stds.append(torch.std(img_x[i].float()))

# mean = torch.mean(torch.tensor(means))
# std = torch.mean(torch.tensor(stds))
# the above should be close to 1 and 0


size = 256
X_train, Y_train = read_xy_from_dir('data/Training', size)
# X_test, Y_test = read_xy_from_dir('data/Testing', size)

# X_tens = torch.from_numpy(X_train)

# plt.imshow(X_train[1], cmap='gray')
# plt.imshow(X_train[2], cmap='gray')
# plt.imshow(X_train[4], cmap='gray')
# plt.imshow(X_train[5], cmap='gray')
# plt.imshow(X_train[6], cmap='gray')
# plt.imshow(X_train[9], cmap='gray')


# X_test = torch.from_numpy(X_test)



def pytorch_transform(dataset):

    normalize = T.Normalize(mean=[0.249], std=[0.2170])

    transforms = T.Compose([
        T.ToTensor(),
        # T.Resize((size, size)),
        normalize,
    ])
    # X_test = np.asarray(X_test)

    dataset = np.array([transforms(dataset[i]) for i in range(len(dataset))])

    dataset = torch.from_numpy(dataset)
    return dataset


# X_train, X_test = pytorch_transform(X_train), pytorch_transform(X_test)



im = cv2.imread('data/Training/glioma_tumor/gg (1).jpg', cv2.IMREAD_GRAYSCALE)
im = transform(Image.fromarray(im))