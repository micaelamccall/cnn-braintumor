import sys,os
sys.path.append(os.path.abspath('./code'))
from torchvision import datasets, transforms as T
import torch
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
import torch.optim as optim
# from data_processing import X_train, Y_train, X_test, Y_test
from data_processing import test_loader, train_loader
from models import PretrainedResNet, PretrainedResNet0
from utils import train, test_model




device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PretrainedResNet = PretrainedResNet.to(device)

criterion = nn.CrossEntropyLoss()

# Experiment # 1 
# Baseline resnet 34 with only the final layer modified so that it 
# outputs the required 4 classes instead of the 1000 classes of the 
optimizer = optim.Adam(PretrainedResNet.fc.parameters(), lr=1e-3)  # only train final layer

num_epochs = 5

losses, accs = [], []
for epoch in range(num_epochs):
    running_loss, acc = train(device, train_loader, PretrainedResNet, optimizer, criterion)
    print(f"Epoch [{epoch+1}/{num_epochs}] - Loss: {running_loss/len(train_loader):.4f} - Acc: {acc:.2f}%")
    losses.append(running_loss), accs.append(acc)


test_loss, test_acc = test_model(device, test_loader, PretrainedResNet, criterion)


# Experiment # 2 
# Baseline resnet 34 with all trainable parameters modified
PretrainedResNet0 = PretrainedResNet0.to(device)
optimizer = optim.Adam(PretrainedResNet0.parameters(), lr=1e-4)