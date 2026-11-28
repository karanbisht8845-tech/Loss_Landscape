import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from dataset import get_data
from model import NeuralNetwork

# Load and convert data.
X_train, X_test, y_train, y_test = get_data()

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)


def train_model(optimizer_name):
    # Reset the seed so each optimizer starts from the same
    # initial model parameters.
    torch.manual_seed(42)

    model = NeuralNetwork(
        input_size=2,
        hidden_sizes=[16, 16],
        output_size=2
    )

    criterion = nn.CrossEntropyLoss()

    if optimizer_name == "SGD":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.01
        )

    elif optimizer_name == "Momentum":
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=0.01,
            momentum=0.9
        )

    elif optimizer_name == "Adam":
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=0.001
        )

    else:
        raise ValueError("Unknown optimizer name")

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


optimizers = ["SGD", "Momentum", "Adam"]
results = {}

for name in optimizers:
    print("\nTraining using", name)

    losses, accuracy = train_model(name)
    results[name] = losses

    print("Final training loss:", round(losses[-1], 4))
    print("Test accuracy:", round(accuracy, 2), "%")

# Plot optimizer comparison.
plt.figure(figsize=(10, 6))

for name in optimizers:
    plt.plot(results[name], label=name)

plt.xlabel("Epochs")
plt.ylabel("Training Loss")
plt.title("Optimizer Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("optimizer_comparison.png", dpi=300)
plt.show()
