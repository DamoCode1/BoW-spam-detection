import torch
import torch.nn as nn
from torch.utils.data import random_split
#import torch.nn.functional as F
from collections import Counter
import pandas as pd
import numpy as np
import re
#from datasets import DatasetDict, load_dataset
from transformers import AutoTokenizer
#import matplotlib.pyplot as plt
#from early_stopping_pytorch import EarlyStopping

device = torch.device("xpu" if torch.xpu.is_available() else "cpu")

focusWords = 512
wordIndex = dict()

class GenerateDataset(torch.utils.data.Dataset):
    def __init__(self, texts, label):
        self.texts = texts
        self.labels = label

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx], self.labels[idx]

def initialiseData():
    print("Reading data:")
    dataframe = pd.read_csv('data.csv') # Remove limit for final train
    print("Data read!")
    labels = torch.tensor(dataframe.iloc[:, 0].values, dtype=torch.long)
    rawText = dataframe.iloc[:, 1].astype(str).tolist()

    print("Processing text:")
    processedText = [re.sub(r'[^a-zA-Z\s]', '', text).lower() for text in rawText]
    splitTexts = [text.split() for text in processedText]
    print("Text processed!")
    freqDict = Counter()
    for words in splitTexts:
        freqDict.update(words)
    mostCommon = freqDict.most_common(focusWords - 1)
    for i, (word, count) in enumerate(mostCommon):
        wordIndex[word] = i
    wordFreqsNumpy = np.zeros((len(processedText), focusWords), dtype=np.float16)
    print("Computing word frequency vectors for raw dataset:")
    for textIndex, text in enumerate(splitTexts):
        rowCounts = Counter(text)
        for word, count in rowCounts.items():
            if word in wordIndex:
                wordFreqsNumpy[textIndex, wordIndex[word]] += 1
            else:
                wordFreqsNumpy[textIndex, focusWords - 1] += 1
    wordFreqs = torch.tensor(wordFreqsNumpy, dtype=torch.float16)
    print("Word frequencies computed!")

    rawDataset = GenerateDataset(wordFreqs, labels)
    trainSize = int(0.8 * len(rawDataset))
    valSize = int(0.15 * len(rawDataset))
    testSize = len(rawDataset) - trainSize - valSize
    return random_split(rawDataset, [trainSize, valSize, testSize], generator = torch.Generator().manual_seed(67))

class detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear1 = nn.Linear(focusWords, 100) #Change input to needed
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(100, 2)

    def forward(self, x):
        x = self.flatten(x)
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x

def train(model, trainSet, valSet):
    curGen = torch.Generator().manual_seed(67)
    trainLoader = torch.utils.data.DataLoader(trainSet, batch_size = 64, shuffle = True, generator = curGen, num_workers=2)
    lossFunc = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr = 0.001)

    epochCount = 67
    for i in range(0, 1):
        model.train()
        print("Epoch: " + str(i))
        for wordFreqs, labels in trainLoader:

            wordFreqs = wordFreqs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(wordFreqs)
            loss = lossFunc(outputs, labels)
            loss.backward()
            optimizer.step()
    torch.save(model.state_dict(), f"trainedModel.sixseven")


if __name__ == '__main__':
    reTrain = input("Retrain model? (Y/N)")
    trainSet, valSet, testSet = initialiseData()
    print("XPU available:", torch.xpu.is_available())
    if torch.xpu.is_available():
        print("Device name:", torch.xpu.get_device_name(0))
    model = detector().to(device).to(torch.float16)
    if reTrain == 'Y':
        train(model, trainSet, valSet)
    else:
        model.load_state_dict(torch.load(f"trainedModel.sixseven", map_location=device))