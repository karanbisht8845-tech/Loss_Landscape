import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from dataset import get_data
from model import NeuralNetwork

X_train, X_test, y_train, y_test = get_data()

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)

architectures = {
    "Shallow Narrow": [8],
    "Deep Network": [16, 16, 16],
    "Wide Network": [64, 64]
}


def train_model(hidden_sizes):
    torch.manual_seed(42)

    model = NeuralNetwork(
        input_size=2,
        hidden_sizes=hidden_sizes,
        output_size=2
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    losses = []
    epochs = 100

    for epoch in range(epochs):
        model.train()

        outputs = model(X_train)
        loss = criterion(outputs, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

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

    return losses, accuracy


results = {}

for name, hidden_sizes in architectures.items():
    print("\nArchitecture:", name)
    print("Hidden layers:", hidden_sizes)

    losses, accuracy = train_model(hidden_sizes)
    results[name] = losses

    print("Final training loss:", round(losses[-1], 4))
    print("Test accuracy:", round(accuracy, 2), "%")

plt.figure(figsize=(10, 6))

for name, losses in results.items():
    plt.plot(losses, label=name)

plt.xlabel("Epochs")
plt.ylabel("Training Loss")
plt.title("Network Depth and Width Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("architecture_comparison.png", dpi=300)
plt.show()
