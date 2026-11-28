
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

from dataset import get_data
from model import NeuralNetwork


# 1. Load the dataset
X_train, X_test, y_train, y_test = get_data()

X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.long)


# 2. Create and train the model
model = NeuralNetwork(input_size=2, hidden_size=16, output_size=2)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

epochs = 100

for epoch in range(epochs):
    outputs = model(X_train)
    loss = criterion(outputs, y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

print("Model training completed!")


# 3. Save the trained parameters
original_parameters = [
    parameter.detach().clone()
    for parameter in model.parameters()
]


# 4. Generate two random directions
torch.manual_seed(42)

directions = []

for parameter in model.parameters():
    d1 = torch.randn_like(parameter)
    d2 = torch.randn_like(parameter)

    # Normalize each direction
    d1 = d1 / (torch.norm(d1) + 1e-10)
    d2 = d2 / (torch.norm(d2) + 1e-10)

    directions.append((d1, d2))


# 5. Create a grid of weight perturbations
alphas = np.linspace(-1, 1, 31)
betas = np.linspace(-1, 1, 31)

loss_surface = np.zeros((len(alphas), len(betas)))


# 6. Calculate loss at every grid point
for i, alpha in enumerate(alphas):
    for j, beta in enumerate(betas):

        with torch.no_grad():
            for parameter, original, (d1, d2) in zip(
                model.parameters(), original_parameters, directions
            ):
                parameter.copy_(original + alpha * d1 + beta * d2)

            outputs = model(X_train)
            current_loss = criterion(outputs, y_train)

            loss_surface[i, j] = current_loss.item()


# 7. Restore original trained parameters
with torch.no_grad():
    for parameter, original in zip(
        model.parameters(), original_parameters
    ):
        parameter.copy_(original)


# 8. Plot the loss landscape
A, B = np.meshgrid(alphas, betas, indexing="ij")

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection="3d")

ax.plot_surface(A, B, loss_surface, cmap="viridis")

ax.set_xlabel("Direction 1")
ax.set_ylabel("Direction 2")
ax.set_zlabel("Loss")

ax.set_title("Neural Network Loss Landscape")


plt.savefig("3D.png")


# 9. Plot contour graph
plt.figure(figsize=(8, 6))

plt.contourf(A, B, loss_surface, levels=30, cmap="viridis")
plt.colorbar(label="Loss")

plt.xlabel("Direction 1")
plt.ylabel("Direction 2")
plt.title("Loss Landscape Contour Plot")


plt.savefig("2D.png")