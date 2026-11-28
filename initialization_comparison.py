
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from dataset import get_data
from model import NeuralNetwork


# Load dataset
X_train, X_test, y_train, y_test = get_data()

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)


# Function to initialize weights
def initialize_weights(model, method):

    # Hidden layer 1
    if method == "Xavier":
        nn.init.xavier_uniform_(model.layer1.weight)
        nn.init.xavier_uniform_(model.layer2.weight)

    elif method == "He":
        nn.init.kaiming_normal_(
            model.layer1.weight, nonlinearity="relu"
        )
        nn.init.kaiming_normal_(
            model.layer2.weight, nonlinearity="relu"
        )

    # Keep output-layer initialization identical
    nn.init.xavier_uniform_(model.output.weight)

    # Set all biases to zero
    nn.init.zeros_(model.layer1.bias)
    nn.init.zeros_(model.layer2.bias)
    nn.init.zeros_(model.output.bias)


# Training function
def train_model(method):

    torch.manual_seed(42)

    model = NeuralNetwork(
        input_size=2,
        hidden_size=16,
        output_size=2
    )

    initialize_weights(model, method)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    losses = []

    for epoch in range(100):

        outputs = model(X_train)

        loss = criterion(outputs, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    # Calculate test accuracy
    model.eval()

    with torch.no_grad():

        predictions = model(X_test)
        predicted_classes = torch.argmax(predictions, dim=1)

        accuracy = (
            (predicted_classes == y_test)
            .float().mean().item()
        ) * 100

    return losses, accuracy


# Compare initialization methods
methods = ["Xavier", "He"]

for method in methods:

    print("\nInitialization:", method)

    losses, accuracy = train_model(method)

    print("Final training loss:", round(losses[-1], 4))
    print("Test accuracy:", round(accuracy, 2), "%")

    plt.plot(losses, label=method)


# Plot comparison
plt.xlabel("Epochs")
plt.ylabel("Training Loss")

plt.title("Xavier vs He Initialization")

plt.legend()
plt.grid(True)

plt.tight_layout()
plt.savefig("initialization_comparison.png", dpi=300)
plt.show()
