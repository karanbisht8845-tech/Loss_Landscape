import torch.nn as nn


class NeuralNetwork(nn.Module):
    def __init__(
        self,
        input_size=2,
        hidden_sizes=None,
        output_size=2
    ):
        super(NeuralNetwork, self).__init__()

        # Use two 16-neuron hidden layers if none are specified.
        if hidden_sizes is None:
            hidden_sizes = [16, 16]

        self.layers = nn.ModuleList()
        previous_size = input_size

        # Create the requested number of hidden layers.
        for hidden_size in hidden_sizes:
            self.layers.append(
                nn.Linear(previous_size, hidden_size)
            )
            previous_size = hidden_size

        self.output = nn.Linear(previous_size, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
            x = self.relu(x)

        x = self.output(x)
        return x
