import matplotlib.pyplot as plt

from sklearn.datasets import make_moons
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def get_data():
    # Generate a nonlinear two-class dataset.
    X, y = make_moons(
        n_samples=2000,
        noise=0.20,
        random_state=42
    )

    # Split into training and testing sets.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Fit the scaler only on training data to avoid data leakage.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    X_train, X_test, y_train, y_test = get_data()

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Input features:", X_train.shape[1])

    plt.figure(figsize=(8, 5))
    plt.scatter(
        X_train[:, 0],
        X_train[:, 1],
        c=y_train,
        cmap="coolwarm",
        edgecolors="black"
    )

    plt.title("Two Moons Training Dataset")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.tight_layout()
    plt.savefig("two_moons_dataset.png", dpi=300)
    plt.show()
