import torch
import torch.nn as nn
from torch.utils.data import random_split
import torch.nn.functional as F
from collections import Counter
import pandas as pd
import numpy as np
import re
import time
from early_stopping_pytorch import EarlyStopping

device = torch.device("xpu" if torch.xpu.is_available() else "cpu")

focusWords = 2048
wordIndex = dict()

class GenerateDataset(torch.utils.data.Dataset):
    def __init__(self, texts, label, rawText):
        self.texts = texts
        self.labels = label
        self.rawText = rawText

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        return self.texts[idx], self.labels[idx], self.rawText[idx]

def initialiseData():
    print("Reading data:")
    dataframe = pd.read_csv('data.csv')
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
    wordFreqsNumpy = np.zeros((len(processedText), focusWords), dtype=np.float32)
    print("Computing word frequency vectors for raw dataset:")
    for textIndex, text in enumerate(splitTexts):
        rowCounts = Counter(text)
        for word, count in rowCounts.items():
            if word in wordIndex:
                wordFreqsNumpy[textIndex, wordIndex[word]] += 1 / len(rowCounts)
            else:
                wordFreqsNumpy[textIndex, focusWords - 1] += 1 / len(rowCounts)
    wordFreqs = torch.tensor(wordFreqsNumpy, dtype=torch.float32)
    print("Word frequencies computed!")

    rawDataset = GenerateDataset(wordFreqs, labels, rawText)
    trainSize = int(0.8 * len(rawDataset))
    valSize = int(0.15 * len(rawDataset))
    testSize = len(rawDataset) - trainSize - valSize
    return random_split(rawDataset, [trainSize, valSize, testSize], generator = torch.Generator().manual_seed(67))

class detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.dropout = nn.Dropout(0.3)
        self.linear1 = nn.Linear(focusWords, 100)
        self.relu = nn.ReLU()
        self.linear2 = nn.Linear(100, 2)

    def forward(self, x):
        x = self.flatten(x)
        x = self.dropout(x)
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        return x

def train(model, trainSet, valSet):
    curGen = torch.Generator().manual_seed(67)
    trainLoader = torch.utils.data.DataLoader(trainSet, batch_size = 64, shuffle = True, generator = curGen, num_workers = 2, pin_memory = True)
    valLoader = torch.utils.data.DataLoader(valSet, batch_size = 64, shuffle = True, generator = curGen, num_workers = 2, pin_memory = True)
    lossFunc = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr = 0.001)
    earlyStopping = EarlyStopping(patience=5, verbose=True, path="earlyStop.sixseven")

    epochCount = 67
    for i in range(0, epochCount):
        startTime = time.time()
        model.train()
        trainTotal = 0.0
        trainCorrect = 0.0
        trainLoss = 0.0
        print("Epoch: " + str(i))
        for wordFreqs, labels, rawText in trainLoader:
            wordFreqs = wordFreqs.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(wordFreqs)
            loss = lossFunc(outputs, labels)
            loss.backward()
            optimizer.step()

            trainTotal += len(labels)
            trainCorrect += (outputs.argmax(1) == labels).sum().item()
            trainLoss += loss.item() * len(labels)

        trainAccuracy = (trainCorrect / trainTotal) * 100
        print("   Training accuracy: " + str(trainAccuracy))
        print("   Training loss: " + str(trainLoss))

        model.eval()
        valTotal = 0.0
        valCorrect = 0.0
        valLoss = 0.0
        for wordFreqs, labels, rawText in valLoader:
            with torch.no_grad():
                wordFreqs = wordFreqs.to(device)
                labels = labels.to(device)
                outputs = model(wordFreqs)
                loss = lossFunc(outputs, labels)

                valTotal += len(labels)
                valCorrect += (outputs.argmax(1) == labels).sum().item()
                valLoss += loss.item() * len(labels)

        valAccuracy = (valCorrect / valTotal) * 100
        print("   Validation accuracy: " + str(valAccuracy))
        print("   Validation loss: " + str(valLoss))
        print("   Epoch time: " + f"{time.time() - startTime:.2f}" + "s")
        earlyStopping(valLoss, model)
        if earlyStopping.early_stop:
            print(f"Early stopping triggered")
            break

    model.load_state_dict(torch.load("earlyStop.sixseven"))
    torch.save(model.state_dict(), f"trainedModel.sixseven")

def test(model, testSet, testCount):
    model.eval()
    testLoader = torch.utils.data.DataLoader(testSet, batch_size = 1, shuffle = True, pin_memory = True)
    j = 0
    for wordFreqs, labels, rawText in testLoader: #Need the text too
        wordFreqs = wordFreqs.to(device)
        labels = labels.to(device)
        output = model(wordFreqs)
        probabilities = F.softmax(output, dim=1)[0].detach().cpu()

        label = labels.item()
        trueLabel, predictedLabel = "", ""
        if label == 0:
            trueLabel = "Safe"
        else:
            trueLabel = "Spam"
        if output.argmax(1).item() == 0:
            predictedLabel = "Safe"
        else:
            predictedLabel = "Spam"
        print(f"   Input: {rawText[0]}")
        print(f"   True label: {trueLabel}, Predicted: {predictedLabel}")

        j += 1
        if j == testCount:
            return

def customTest(model, rawText):
    model.eval()
    words = re.sub(r'[^a-zA-Z\s]', '', rawText).lower().split()
    wordFreqsNumpy = np.zeros((1, focusWords), dtype = np.float32)
    for word in words:
        if word in wordIndex:
            wordFreqsNumpy[0, wordIndex[word]] += 1 / len(words)
        else:
            wordFreqsNumpy[0, focusWords - 1] += 1 / len(words)
    wordFreqs = torch.tensor(wordFreqsNumpy, dtype = torch.float32).to(device)
    with torch.no_grad():
        output = model(wordFreqs)
        probabilities = F.softmax(output, dim=1)[0].detach().cpu()
        prediction = output.argmax(1).item()
        if prediction == 0:
            print("This is a safe email")
        else:
            print("This is spam!")


if __name__ == '__main__':
    print("XPU available:", torch.xpu.is_available())
    if torch.xpu.is_available():
        print("Device name:", torch.xpu.get_device_name(0))
    model = detector().to(device)
    trainSet, valSet, testSet = initialiseData()

    reTrain = input("Retrain model? (Y/N)")
    if reTrain == 'Y':
        train(model, trainSet, valSet)
    else:
        model.load_state_dict(torch.load(f"trainedModel.sixseven", map_location=device))

    runTestSet = input("Run test set? (Y/N)")
    if runTestSet == 'Y':
        test(model, testSet, 4)
    else:
        while True:
            testInput = input("Test input: ")
            customTest(model, testInput)