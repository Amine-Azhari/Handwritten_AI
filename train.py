import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from model import CNN

def main():
    # Load MNIST
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    trainset = torchvision.datasets.MNIST(root='./data', train=True, download=True, transform=transform)
    testset  = torchvision.datasets.MNIST(root='./data', train=False, download=True, transform=transform)

    trainloader = DataLoader(trainset, batch_size=64, shuffle=True)
    testloader  = DataLoader(testset, batch_size=64, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = CNN().to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    # Training
    epochs = 10
    model.train()
    for epoch in range(epochs):
        running_loss = 0.0
        for images, labels in trainloader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images) # predicted labels
            loss = loss_fn(outputs, labels) # compare predicted to real labels
            loss.backward() # Backpropagation
            optimizer.step()

            running_loss += loss.item()

        print(f"Epoch: {epoch+1}, Loss: {running_loss/len(trainloader):.4f}")

    # Test
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, pred = torch.max(outputs, 1) # gets the class with the highest probability (basically the prediction)
            # it returns : values, indexes. We don't care about values but mostly about index (prediction)
            total += labels.size(0)
            correct += (pred == labels).sum().item()

    print(f"Accuracy: {100 * correct/total:.2f}%")

    # Save weights
    torch.save(model.state_dict(), "mnist_CNN.pth")
    print("Saved model to mnist_CNN.pth")

if __name__ == "__main__":
    main()
