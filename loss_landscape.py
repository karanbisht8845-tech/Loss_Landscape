import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from dataset import get_data
from model import NeuralNetwork

torch.manual_seed(42)

# Load training data.
X_train, X_test, y_train, y_test = get_data()

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)

# Train the baseline model.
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

epochs = 100

for epoch in range(epochs):
    model.train()

    outputs = model(X_train)
    loss = criterion(outputs, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print("Model training completed.")
print("Final training loss:", round(loss.item(), 4))

# Save the trained parameters.
original_parameters = [
    parameter.detach().clone() for parameter in model.parameters()
]

# Generate two random directions.
# Each parameter tensor gets a normalized direction tensor.
torch.manual_seed(42)

directions = []

for parameter in model.parameters():
    direction_1 = torch.randn_like(parameter)
    direction_2 = torch.randn_like(parameter)

    direction_1 = direction_1 / (
        torch.norm(direction_1) + 1e-10
    )
    direction_2 = direction_2 / (
        torch.norm(direction_2) + 1e-10
    )

    directions.append((direction_1, direction_2))

# Define a 31 by 31 grid of perturbations.
alphas = np.linspace(-1, 1, 31)
betas = np.linspace(-1, 1, 31)

loss_surface = np.zeros((len(alphas), len(betas)))

# Evaluate training loss at every point on the grid.
model.eval()

for i, alpha in enumerate(alphas):
    for j, beta in enumerate(betas):
        with torch.no_grad():
            for parameter, original, direction_pair in zip(
                model.parameters(), original_parameters, directions
            ):
                direction_1, direction_2 = direction_pair

                parameter.copy_(
                    original
                    + float(alpha) * direction_1
                    + float(beta) * direction_2
                )

            outputs = model(X_train)
            current_loss = criterion(outputs, y_train)
            loss_surface[i, j] = current_loss.item()

# Restore the original trained parameters.
with torch.no_grad():
    for parameter, original in zip(
        model.parameters(), original_parameters
    ):
        parameter.copy_(original)

A, B = np.meshgrid(alphas, betas, indexing="ij")

# 3D surface plot.
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")

ax.plot_surface(
    A, B, loss_surface, cmap="viridis", edgecolor="none"
)

ax.set_xlabel("Direction 1")
ax.set_ylabel("Direction 2")
ax.set_zlabel("Training Loss")
ax.set_title("Neural Network Loss Landscape")

plt.tight_layout()
plt.savefig("loss_landscape_3D.png", dpi=300)
plt.show()

# 2D contour plot.
plt.figure(figsize=(8, 6))

contour = plt.contourf(
    A, B, loss_surface, levels=30, cmap="viridis"
)

plt.colorbar(contour, label="Training Loss")
plt.xlabel("Direction 1")
plt.ylabel("Direction 2")
plt.title("Neural Network Loss Landscape: Contour Plot")

plt.tight_layout()
plt.savefig("loss_landscape_2D.png", dpi=300)
plt.show()
