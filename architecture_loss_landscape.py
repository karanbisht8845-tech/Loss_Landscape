
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from dataset import get_data
from model import NeuralNetwork


# 1. Load dataset
X_train, X_test, y_train, y_test = get_data()

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)


# 2. Define architectures
architectures = {
    "Shallow Narrow": [8],
    "Deep Network": [16, 16, 16],
    "Wide Network": [64, 64]
}


# 3. Train a network
def train_model(hidden_sizes):

    torch.manual_seed(42)

    model = NeuralNetwork(
        input_size=2,
        hidden_sizes=hidden_sizes,
        output_size=2
    )

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=0.001
    )

    for epoch in range(100):

        outputs = model(X_train)
        loss = criterion(outputs, y_train)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Calculate test accuracy
    model.eval()

    with torch.no_grad():

        predictions = model(X_test)
        predicted_classes = torch.argmax(predictions, dim=1)

        accuracy = (
            (predicted_classes == y_test)
            .float().mean().item()
        ) * 100

    return model, loss.item(), accuracy


# 4. Calculate loss landscape
def calculate_landscape(model):

    criterion = nn.CrossEntropyLoss()

    # Save original trained parameters
    original_parameters = [
        p.detach().clone() for p in model.parameters()
    ]

    # Generate two random directions
    torch.manual_seed(123)

    directions = []

    for parameter in model.parameters():

        d1 = torch.randn_like(parameter)
        d2 = torch.randn_like(parameter)

        # Scale directions according to parameter size
        scale = torch.norm(parameter) + 1e-10

        d1 = d1 * scale / (torch.norm(d1) + 1e-10)
        d2 = d2 * scale / (torch.norm(d2) + 1e-10)

        directions.append((d1, d2))

    # Create coordinate grid
    values = np.linspace(-0.5, 0.5, 21)

    loss_surface = np.zeros((21, 21))

    # Calculate loss at every grid point
    for i, alpha in enumerate(values):

        for j, beta in enumerate(values):

            with torch.no_grad():

                for parameter, original, (d1, d2) in zip(
                    model.parameters(),
                    original_parameters,
                    directions
                ):

                    parameter.copy_(
                        original + alpha * d1 + beta * d2
                    )

                outputs = model(X_train)
                loss = criterion(outputs, y_train)

                loss_surface[i, j] = loss.item()

    # Restore original trained parameters
    with torch.no_grad():

        for parameter, original in zip(
            model.parameters(), original_parameters
        ):

            parameter.copy_(original)

    return values, loss_surface


# 5. Run all architecture experiments
results = {}

for name, hidden_sizes in architectures.items():

    print("\nTraining:", name)

    model, final_loss, accuracy = train_model(hidden_sizes)

    print("Training loss:", round(final_loss, 4))
    print("Test accuracy:", round(accuracy, 2), "%")

    values, surface = calculate_landscape(model)

    results[name] = (values, surface)


# 6. Plot contour comparison
fig, axes = plt.subplots(1, 3, figsize=(16, 5))

for ax, (name, result) in zip(axes, results.items()):

    values, surface = result

    contour = ax.contourf(
        values,
        values,
        surface,
        levels=30,
        cmap="viridis"
    )

    ax.set_title(name)
    ax.set_xlabel("Direction 1")
    ax.set_ylabel("Direction 2")

    fig.colorbar(contour, ax=ax, label="Loss")


fig.suptitle("Loss Landscape Comparison of Neural Network Architectures")

plt.tight_layout()

plt.savefig(
    "architecture_loss_landscape.png",
    dpi=300
)

plt.show()
