import torch
import torch.nn as nn
from torch.utils.data import random_split
#import torch.nn.functional as F
#from collections import Counter
import pandas as pd
import re
#from datasets import DatasetDict, load_dataset
from transformers import AutoTokenizer
#import matplotlib.pyplot as plt
#from early_stopping_pytorch import EarlyStopping

focusWords = 512
vocabulary = [focusWords]

class GenerateDataset(torch.utils.data.Dataset):
    def __init__(self, texts, label):
        self.texts = texts
        self.labels = label

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return {
            "text": self.texts[idx],
            "label": self.labels[idx]
        }

def initialiseData():
    print("Reading data:")
    dataframe = pd.read_csv('data.csv')
    print("Data read!")
    labels = torch.tensor(dataframe.iloc[:, 0].values, dtype=torch.float32)
    rawText = dataframe.iloc[:, 1].astype(str).tolist()

    print("Processing text:")
    processedText = [re.sub(r'[^a-zA-Z\s]', '', text).lower() for text in rawText]
    print("Text processed!")
    freqDict = dict()
    for text in processedText:
        for word in text.split():
            freqDict[word] = freqDict.get(word, 0) + 1
    wordCountVector = [{"count": b, "word": a} for a, b in freqDict.items()]
    wordCountVector.sort(key = lambda x: x["count"], reverse=True)
    for i in range(0, focusWords - 1):
        vocabulary.append(wordCountVector[i]["word"])

    rawDataset = GenerateDataset(processedText, labels)
    trainSize = int(0.8 * len(rawDataset))
    valSize = int(0.15 * len(rawDataset))
    testSize = len(rawDataset) - trainSize - valSize

    return random_split(rawDataset, [trainSize, valSize, testSize], generator = torch.Generator().manual_seed(67))

class classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(focusWords, 100) #Change input to needed
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(100, 1)

    def forward(self, x):
        x = self.flatten(x)
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x

if __name__ == '__main__':
    trainSet, valSet, testSet = initialiseData()
