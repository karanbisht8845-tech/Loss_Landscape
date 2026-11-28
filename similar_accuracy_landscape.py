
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


# 2. Train a network using a selected random seed
def train_model(seed):

    torch.manual_seed(seed)

    model = NeuralNetwork(
        input_size=2,
        hidden_sizes=[16, 16],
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

    # Evaluate model
    model.eval()

    with torch.no_grad():

        predictions = model(X_test)
        predicted_classes = torch.argmax(predictions, dim=1)

        accuracy = (
            (predicted_classes == y_test)
            .float().mean().item()
        ) * 100

        train_outputs = model(X_train)
        train_loss = criterion(train_outputs, y_train).item()

    return model, train_loss, accuracy


# 3. Calculate a two-dimensional loss landscape
def calculate_landscape(model):

    criterion = nn.CrossEntropyLoss()

    original_parameters = [
        p.detach().clone() for p in model.parameters()
    ]

    # Use the same random directions for both models
    torch.manual_seed(123)

    directions = []

    for parameter in model.parameters():

        d1 = torch.randn_like(parameter)
        d2 = torch.randn_like(parameter)

        scale = torch.norm(parameter) + 1e-10

        d1 = d1 * scale / (torch.norm(d1) + 1e-10)
        d2 = d2 * scale / (torch.norm(d2) + 1e-10)

        directions.append((d1, d2))

    values = np.linspace(-0.5, 0.5, 21)

    surface = np.zeros((21, 21))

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

                surface[i, j] = loss.item()

    # Restore original weights
    with torch.no_grad():

        for parameter, original in zip(
            model.parameters(), original_parameters
        ):

            parameter.copy_(original)

    return values, surface


# 4. Train two networks using different seeds
model_A, loss_A, accuracy_A = train_model(42)

model_B, loss_B, accuracy_B = train_model(123)

print("\nNetwork A")
print("Training loss:", round(loss_A, 4))
print("Test accuracy:", round(accuracy_A, 2), "%")

print("\nNetwork B")
print("Training loss:", round(loss_B, 4))
print("Test accuracy:", round(accuracy_B, 2), "%")

print(
    "\nAccuracy difference:",
    round(abs(accuracy_A - accuracy_B), 2),
    "percentage points"
)


# 5. Calculate landscapes
values_A, surface_A = calculate_landscape(model_A)

values_B, surface_B = calculate_landscape(model_B)



# 6. Plot both landscapes with a shared colour scale

fig, axes = plt.subplots(
    1, 2,
    figsize=(13, 5),
    constrained_layout=True
)

common_min = min(surface_A.min(), surface_B.min())
common_max = max(surface_A.max(), surface_B.max())

levels = np.linspace(common_min, common_max, 30)

plot_A = axes[0].contourf(
    values_A, values_A, surface_A,
    levels=levels, cmap="viridis"
)

axes[0].set_title("Network A - Seed 42")
axes[0].set_xlabel("Direction 1")
axes[0].set_ylabel("Direction 2")

plot_B = axes[1].contourf(
    values_B, values_B, surface_B,
    levels=levels, cmap="viridis"
)

axes[1].set_title("Network B - Seed 123")
axes[1].set_xlabel("Direction 1")
axes[1].set_ylabel("Direction 2")

fig.colorbar(
    plot_B,
    ax=axes,
    label="Training Loss",
    shrink=0.85
)

fig.suptitle("Loss Landscapes of Two Neural Networks")

plt.savefig(
    "similar_accuracy_landscape.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()
