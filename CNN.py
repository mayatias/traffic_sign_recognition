import torch
import torch.nn as nn
from torch.ao.nn.quantized.modules import dropout

class CNN(nn.Module):
  def __init__(self):
      super().__init__()
      conv1 = nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1)
      batch_norm1 = nn.BatchNorm2d(32)
      activation_layer1 = nn.ReLU(inplace=True)
      self.conv1 = nn.Sequential(conv1, batch_norm1, activation_layer1)
      self.pool1 = nn.MaxPool2d(2)
      conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)
      batch_norm2 = nn.BatchNorm2d(64)
      activation_layer2 = nn.ReLU(inplace=True)
      self.conv2 = nn.Sequential(conv2, batch_norm2, activation_layer2)
      self.pool2 = nn.MaxPool2d(2)
      conv3 = nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1)
      batch_norm3 = nn.BatchNorm2d(128)
      activation_layer3 = nn.ReLU(inplace=True)
      self.conv3 = nn.Sequential(conv3, batch_norm3, activation_layer3)
      self.pool3 = nn.MaxPool2d(2)
      self.flatten = nn.Flatten()
      linear1 = nn.LazyLinear(256)
      activation_layer = nn.ReLU(inplace=True)
      #dropout = nn.Dropout(0.5)
      linear2 = nn.Linear(256, 43)
      self.f = nn.Sequential(linear1, activation_layer, linear2)
  def forward(self, x):
    x = self.conv1(x)
    x = self.pool1(x)
    x = self.conv2(x)
    x = self.pool2(x)
    x = self.conv3(x)
    x = self.pool3(x)
    x = self.flatten(x)
    output = self.f(x)
    return output