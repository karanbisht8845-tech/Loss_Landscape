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


def initialize_weights(model, method):
    # Initialize hidden-layer weights.
    for layer in model.layers:
        if method == "Xavier":
            nn.init.xavier_uniform_(layer.weight)

        elif method == "He":
            nn.init.kaiming_normal_(
                layer.weight,
                nonlinearity="relu"
            )

        else:
            raise ValueError("Unknown initialization method")

        nn.init.zeros_(layer.bias)

    # Use the same output-layer initialization for both methods.
    nn.init.xavier_uniform_(model.output.weight)
    nn.init.zeros_(model.output.bias)


def train_model(method):
    torch.manual_seed(42)

    model = NeuralNetwork(
        input_size=2,
        hidden_sizes=[16, 16],
        output_size=2
    )

    initialize_weights(model, method)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    losses = []

    for epoch in range(100):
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


methods = ["Xavier", "He"]
all_results = {}

for method in methods:
    print("\nInitialization:", method)

    losses, accuracy = train_model(method)
    all_results[method] = losses

    print("Final training loss:", round(losses[-1], 4))
    print("Test accuracy:", round(accuracy, 2), "%")

plt.figure(figsize=(10, 6))

for method in methods:
    plt.plot(all_results[method], label=method)

plt.xlabel("Epochs")
plt.ylabel("Training Loss")
plt.title("Xavier vs He Initialization")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("initialization_comparison.png", dpi=300)
plt.show()
