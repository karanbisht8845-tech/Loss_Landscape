
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from dataset import get_data
from model import NeuralNetwork


# Step 1: Load dataset

X_train, X_test, y_train, y_test = get_data()


# Step 2: Convert NumPy arrays into PyTorch tensors

X_train = torch.tensor(X_train, dtype=torch.float32)
X_test = torch.tensor(X_test, dtype=torch.float32)

y_train = torch.tensor(y_train, dtype=torch.long)
y_test = torch.tensor(y_test, dtype=torch.long)


# Step 3: Create neural network

model = NeuralNetwork(
    input_size=2,
    hidden_size=16,
    output_size=2
)


# Step 4: Define loss function

criterion = nn.CrossEntropyLoss()


# Step 5: Define optimizer

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)


# Step 6: Store loss values

loss_values = []


# Step 7: Training loop

epochs = 100

for epoch in range(epochs):

    # Set model to training mode
    model.train()

    # Forward propagation
    outputs = model(X_train)

    # Calculate loss
    loss = criterion(outputs, y_train)

    # Clear previous gradients
    optimizer.zero_grad()

    # Backpropagation
    loss.backward()

    # Update weights
    optimizer.step()

    # Store loss
    loss_values.append(loss.item())

    if (epoch + 1) % 10 == 0:

        print(
            f"Epoch [{epoch+1}/{epochs}], "
            f"Loss: {loss.item():.4f}"
        )


# Step 8: Evaluate model

model.eval()

with torch.no_grad():

    predictions = model(X_test)

    predicted_classes = torch.argmax(
        predictions,
        dim=1
    )

    accuracy = (
        (predicted_classes == y_test)
        .float()
        .mean()
        .item()
    ) * 100


print("\nFinal Test Accuracy:", round(accuracy, 2), "%")


# Step 9: Plot training loss

plt.figure(figsize=(8, 5))

plt.plot(loss_values)

plt.xlabel("Epoch")
plt.ylabel("Training Loss")

plt.title("Training Loss Curve")

plt.grid(True)

plt.savefig("plot.png")
