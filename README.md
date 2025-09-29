# CIFAR-10 Image Classification with CNN

This project trains and evaluates a Convolutional Neural Network (CNN) on the CIFAR-10 dataset using PyTorch.

## Project Structure
```
.
├── main.py        # Training, evaluation, and model saving script
├── data/          # CIFAR-10 dataset (auto-downloaded)
```

## Features
- Loads CIFAR-10 dataset with torchvision
- Defines a CNN with multiple Conv, ReLU, and MaxPool layers
- Trains the model using SGD optimizer and CrossEntropyLoss
- Saves trained weights to `cifar_net.pth`
- Evaluates accuracy on the test set

## Requirements
Refer to `requirements.txt`.

## Usage
Install dependencies:
```bash
pip install -r requirements.txt
```

Run the script:
```bash
python main.py
```

The trained model will be saved as:
```
cifar_net.pth
```
