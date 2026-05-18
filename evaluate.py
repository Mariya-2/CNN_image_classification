import torch
import torchvision
import torchvision.transforms as transforms
from model import CNNClassifier
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Load test data
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])
test_dataset = torchvision.datasets.CIFAR10(
    root="./data", train=False, download=True, transform=transform
)
test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=64, shuffle=False)

# Load saved model
model = CNNClassifier().to(device)
model.load_state_dict(torch.load("cnn_model.pth"))
model.eval()

# Evaluate
all_preds = []
all_labels = []

with torch.no_grad():
    correct = 0
    total = 0
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

accuracy = 100 * correct / total
print(f"Test Accuracy: {accuracy:.2f}%")

# Save accuracy to file
with open("results.txt", "w") as f:
    f.write(f"Test Accuracy: {accuracy:.2f}%\n")

# Confusion Matrix
cm = confusion_matrix(all_labels, all_preds)
classes = ['airplane','automobile','bird','cat','deer',
           'dog','frog','horse','ship','truck']

plt.figure(figsize=(10,7))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)

plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.savefig("confusion_matrix.png")
plt.close()

print("Confusion matrix image saved.")


import matplotlib.pyplot as plt
import numpy as np

# CIFAR-10 class names
classes = ['airplane','automobile','bird','cat','deer',
           'dog','frog','horse','ship','truck']

def imshow(img):
    img = img / 2 + 0.5  # unnormalize
    npimg = img.numpy()
    plt.imshow(np.transpose(npimg, (1, 2, 0)))
    plt.axis("off")

# Show some predictions
dataiter = iter(test_loader)
images, labels = next(dataiter)

images = images.to(device)
outputs = model(images)

_, predicted = torch.max(outputs, 1)

plt.figure(figsize=(12,6))

for i in range(6):
    plt.subplot(2,3,i+1)
    imshow(images[i].cpu())
    plt.title(f"P: {classes[predicted[i]]}\nT: {classes[labels[i]]}")
    plt.axis("off")

plt.tight_layout()
plt.savefig("sample_predictions.png")
plt.show()