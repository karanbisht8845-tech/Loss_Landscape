import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from dataset import get_data
from model import NeuralNetwork

# Reproducibility.
torch.manual_seed(42)

# Load and convert the dataset.
X_train, X_test, y_train, y_test = get_data()

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

# Create the baseline network: 2 -> 16 -> 16 -> 2.
model = NeuralNetwork(
    input_size=2,
    hidden_sizes=[16, 16],
    output_size=2
)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

loss_values = []
epochs = 100

for epoch in range(epochs):
    model.train()

    outputs = model(X_train)
    loss = criterion(outputs, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    loss_values.append(loss.item())

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch [{epoch + 1}/{epochs}], "
            f"Loss: {loss.item():.4f}"
        )

# Evaluate on held-out test data.
model.eval()

with torch.no_grad():
    predictions = model(X_test)
    predicted_classes = torch.argmax(predictions, dim=1)

    accuracy = (
        (predicted_classes == y_test)
        .float()
        .mean()
        .item()
    ) * 100

print("Test Accuracy:", round(accuracy, 2), "%")

# Plot and save the training loss curve.
plt.figure(figsize=(8, 5))
plt.plot(loss_values)
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Baseline Model: Training Loss")
plt.grid(True)
plt.tight_layout()
plt.savefig("baseline_training_loss.png", dpi=300)
plt.show()
