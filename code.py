import argparse
import random
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from sklearn.datasets import fetch_openml
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from torch.utils.data import DataLoader, TensorDataset


def set_global_seed(seed: int) -> None:
    """Set seeds for reproducibility across numpy, torch, and python."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_data(student_number: int) -> Dict[str, np.ndarray]:
    """
    Load MNIST-784, sample exactly 10,000 points with stratification,
    normalize to [0,1], and split into 70/15/15 train/validation/test.
    """
    seed = student_number % 200

    # MNIST-784 already comes flattened as 784-dimensional vectors.
    mnist = fetch_openml("mnist_784", version=1, as_frame=False)
    X = mnist.data.astype(np.float32) / 255.0
    y = mnist.target.astype(np.int64)

    # Select exactly 10,000 samples while preserving class ratios.
    _, X_sub, _, y_sub = train_test_split(
        X,
        y,
        test_size=10000,
        stratify=y,
        random_state=seed,
    )

    # 70% train and 30% temporary split
    X_train, X_temp, y_train, y_temp = train_test_split(
        X_sub,
        y_sub,
        test_size=0.30,
        stratify=y_sub,
        random_state=seed,
    )

    # Split temporary data equally into validation and test (15% each)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        stratify=y_temp,
        random_state=seed,
    )

    return {
        "seed": seed,
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_test": X_test,
        "y_test": y_test,
    }


def train_decision_tree(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int,
) -> Tuple[List[Dict[str, float]], Dict[str, DecisionTreeClassifier]]:
    """Train pre-pruned and fully grown decision trees and collect metrics."""
    configs = [
        {"name": "Pre-pruned (max_depth=3)", "short": "max_depth=3", "max_depth": 3},
        {"name": "Pre-pruned (max_depth=5)", "short": "max_depth=5", "max_depth": 5},
        {"name": "Fully grown (no max_depth)", "short": "full tree", "max_depth": None},
    ]

    results: List[Dict[str, float]] = []
    models: Dict[str, DecisionTreeClassifier] = {}

    for cfg in configs:
        model = DecisionTreeClassifier(max_depth=cfg["max_depth"], random_state=seed)
        model.fit(X_train, y_train)

        train_acc = accuracy_score(y_train, model.predict(X_train))
        val_acc = accuracy_score(y_val, model.predict(X_val))

        results.append(
            {
                "model_name": cfg["name"],
                "short_name": cfg["short"],
                "train_accuracy": train_acc,
                "validation_accuracy": val_acc,
            }
        )
        models[cfg["name"]] = model

    return results, models


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    activation_name: str,
    seed: int,
    epochs: int = 15,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
) -> Dict[str, object]:
    """Train one MLP model with the selected activation function."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    activation_map = {
        "relu": nn.ReLU(),
        "tanh": nn.Tanh(),
        "sigmoid": nn.Sigmoid(),
    }
    if activation_name.lower() not in activation_map:
        raise ValueError(f"Unsupported activation function: {activation_name}")

    model = nn.Sequential(
        nn.Linear(784, 128),
        activation_map[activation_name.lower()],
        nn.Linear(128, 10),
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    train_dataset = TensorDataset(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(y_train).long(),
    )
    val_dataset = TensorDataset(
        torch.from_numpy(X_val).float(),
        torch.from_numpy(y_val).long(),
    )

    # Seeded generator keeps mini-batch shuffling reproducible.
    generator = torch.Generator()
    generator.manual_seed(seed)

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
    )
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    train_losses: List[float] = []
    train_accuracies: List[float] = []
    val_accuracies: List[float] = []

    for _ in range(epochs):
        model.train()
        running_loss = 0.0
        sample_count = 0

        for x_batch, y_batch in train_loader:
            x_batch = x_batch.to(device)
            y_batch = y_batch.to(device)

            optimizer.zero_grad()
            logits = model(x_batch)
            loss = criterion(logits, y_batch)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * x_batch.size(0)
            sample_count += x_batch.size(0)

        train_losses.append(running_loss / sample_count)

        model.eval()
        train_correct = 0
        train_total = 0
        with torch.no_grad():
            for x_batch, y_batch in train_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                preds = torch.argmax(model(x_batch), dim=1)
                train_correct += (preds == y_batch).sum().item()
                train_total += y_batch.size(0)
        train_accuracies.append(train_correct / train_total)

        correct = 0
        total = 0
        with torch.no_grad():
            for x_batch, y_batch in val_loader:
                x_batch = x_batch.to(device)
                y_batch = y_batch.to(device)
                preds = torch.argmax(model(x_batch), dim=1)
                correct += (preds == y_batch).sum().item()
                total += y_batch.size(0)

        val_accuracies.append(correct / total)

    return {
        "activation": activation_name.lower(),
        "model": model,
        "train_losses": train_losses,
        "train_accuracies": train_accuracies,
        "val_accuracies": val_accuracies,
    }


def evaluate_model(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    model_type: str,
) -> Dict[str, float]:
    """Compute test-set metrics: accuracy, precision, recall, and F1-score."""
    if model_type == "sklearn":
        y_pred = model.predict(X_test)
    elif model_type == "torch":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model.eval()
        with torch.no_grad():
            x_tensor = torch.from_numpy(X_test).float().to(device)
            logits = model(x_tensor)
            y_pred = torch.argmax(logits, dim=1).cpu().numpy()
    else:
        raise ValueError("model_type must be 'sklearn' or 'torch'.")

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, average="macro", zero_division=0),
        "recall": recall_score(y_test, y_pred, average="macro", zero_division=0),
        "f1_score": f1_score(y_test, y_pred, average="macro", zero_division=0),
    }


def print_decision_tree_table(results: List[Dict[str, float]]) -> None:
    """Print train vs validation accuracy for each decision tree (report-ready table)."""
    print("\n=== Decision Tree: Training vs Validation Accuracy ===")
    print("| Model       | Train Acc | Val Acc |")
    print("| ----------- | --------- | ------- |")
    for row in results:
        print(
            f"| {row['short_name']:<11s} | "
            f"{row['train_accuracy'] * 100:7.2f}% | "
            f"{row['validation_accuracy'] * 100:6.2f}% |"
        )


def print_metrics(title: str, metrics: Dict[str, float]) -> None:
    """Print test metrics as ratios (assignment format) and as percentages."""
    print(f"\n{title}")
    print(f"Accuracy : {metrics['accuracy']:.4f}  ({metrics['accuracy'] * 100:.2f}%)")
    print(f"Precision: {metrics['precision']:.4f}  ({metrics['precision'] * 100:.2f}%)")
    print(f"Recall   : {metrics['recall']:.4f}  ({metrics['recall'] * 100:.2f}%)")
    print(f"F1-score : {metrics['f1_score']:.4f}  ({metrics['f1_score'] * 100:.2f}%)")


def print_mlp_train_val_table(mlp_runs: List[Dict[str, object]]) -> None:
    """Print MLP training vs validation accuracy (and final loss) for the report."""
    print("\n=== MLP: Training vs Validation Accuracy ===")
    print(
        "| Activation | Final Train Acc | Final Val Acc | Best Val Acc | Best Val (epoch) | "
        "Final Loss |"
    )
    print(
        "| ---------- | ----------------- | ------------- | ------------ | ---------------- | "
        "---------- |"
    )
    for run in mlp_runs:
        train_acc = run["train_accuracies"]  # type: ignore[assignment]
        val_acc = run["val_accuracies"]  # type: ignore[assignment]
        losses = run["train_losses"]  # type: ignore[assignment]
        assert isinstance(train_acc, list) and isinstance(val_acc, list)
        assert isinstance(losses, list)
        final_train = train_acc[-1]
        final_val = val_acc[-1]
        best_val = max(val_acc)
        best_epoch = int(np.argmax(val_acc)) + 1  # 1-based epoch index
        final_loss = float(losses[-1])
        print(
            f"| {run['activation']:<10s} | "
            f"{final_train * 100:15.2f}% | "
            f"{final_val * 100:12.2f}% | "
            f"{best_val * 100:11.2f}% | "
            f"{best_epoch:16d} | "
            f"{final_loss:10.4f} |"
        )


def print_assignment_interpretation(
    dt_results: List[Dict[str, float]],
    mlp_runs: List[Dict[str, object]],
    dt_test_accuracy: float,
    best_mlp_test_accuracy: float,
    best_mlp_name: str,
) -> None:
    """
    Concise, rubric-style discussion: bias-variance, fit, convergence,
    and interpretability vs performance (DT vs MLP).
    """
    print("\n=== Discussion (for the written report) ===\n")

    print("1. Decision trees: bias-variance and fit")
    for row in dt_results:
        tr = row["train_accuracy"]
        va = row["validation_accuracy"]
        gap = tr - va
        name = row["short_name"]
        if gap > 0.15 and tr > 0.90:
            fit = (
                f"Large train-val gap ({gap * 100:.1f} pp) with high training accuracy "
                "suggests overfitting: the tree memorizes training noise."
            )
        elif tr < 0.65 and va < 0.65:
            fit = (
                "Low training and validation accuracy suggests underfitting / "
                "high bias: the model is too simple for MNIST."
            )
        else:
            fit = (
                "Moderate train and validation accuracy with a smaller gap suggests "
                "a better bias-variance tradeoff for this depth constraint."
            )
        print(f"   - {name}: train={tr * 100:.2f}%, val={va * 100:.2f}%. {fit}")

    full = next((r for r in dt_results if r["short_name"] == "full tree"), None)
    shallow = next((r for r in dt_results if r["short_name"] == "max_depth=3"), None)
    if full and shallow:
        print(
            "\n   Summary: A shallow tree (e.g., max_depth=3) typically exhibits higher bias "
            "(underfitting). A full tree can achieve very high training accuracy but often "
            "loses generalization (variance / overfitting), visible as lower validation accuracy "
            f"({full['validation_accuracy'] * 100:.2f}% here) despite "
            f"{full['train_accuracy'] * 100:.2f}% on training data."
        )

    print("\n2. MLP: generalization and convergence speed")
    for run in mlp_runs:
        val_acc = run["val_accuracies"]  # type: ignore[assignment]
        assert isinstance(val_acc, list)
        best_ep = int(np.argmax(val_acc)) + 1
        best_v = max(val_acc)
        final_tr = run["train_accuracies"][-1]  # type: ignore[index]
        final_va = val_acc[-1]
        gap = final_tr - final_va
        print(
            f"   - {run['activation']}: best validation accuracy {best_v * 100:.2f}% "
            f"at epoch {best_ep}; final train {final_tr * 100:.2f}%, final val {final_va * 100:.2f}% "
            f"(train-val gap {gap * 100:.1f} pp)."
        )
        if gap < 0.05:
            print(
                "     Train and validation accuracy remain close at the end -> strong "
                "generalization on this split; cross-entropy loss trends downward over epochs "
                "(see loss_curve.png), i.e., stable convergence within the training budget."
            )

    print("\n3. Interpretability vs performance (Decision Tree vs MLP)")
    print(
        "   - Decision tree: Rules and splits are easy to inspect (interpretable), but "
        "axis-aligned splits on pixels limit accuracy on MNIST compared to a neural model."
    )
    print(
        "   - MLP: Less interpretable (weights are not simple rules), but it learns "
        "nonlinear representations and typically achieves higher test accuracy on this task."
    )
    print(
        f"\n   Numbers on the held-out test set: best decision tree accuracy "
        f"{dt_test_accuracy:.4f}; best MLP ({best_mlp_name}) accuracy {best_mlp_test_accuracy:.4f}."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="CMPE 442 HW2: Decision Tree vs MLP on MNIST."
    )
    parser.add_argument(
        "--student_number",
        type=int,
        default=11867592942,
        help="Student number used to compute seed (student_number %% 200). Default: 11867592942.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=15,
        help="Number of epochs for MLP training.",
    )
    args = parser.parse_args()

    seed = args.student_number % 200
    set_global_seed(seed)

    data = load_data(args.student_number)
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    print(f"Seed used: {data['seed']}")
    print(
        f"Split sizes -> Train: {len(y_train)}, Validation: {len(y_val)}, Test: {len(y_test)}"
    )

    # Decision Tree experiments
    dt_results, dt_models = train_decision_tree(X_train, y_train, X_val, y_val, seed)
    print_decision_tree_table(dt_results)

    # Select best validation tree for final test evaluation
    best_dt_result = max(dt_results, key=lambda x: x["validation_accuracy"])
    best_dt_model = dt_models[best_dt_result["model_name"]]
    dt_test_metrics = evaluate_model(best_dt_model, X_test, y_test, model_type="sklearn")
    print_metrics(
        f"=== Best Decision Tree Test Metrics ({best_dt_result['model_name']}) ===",
        dt_test_metrics,
    )

    # MLP experiments with two activations
    mlp_runs = [
        train_mlp(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            activation_name="relu",
            seed=seed,
            epochs=args.epochs,
        ),
        train_mlp(
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            y_val=y_val,
            activation_name="tanh",
            seed=seed,
            epochs=args.epochs,
        ),
    ]

    print_mlp_train_val_table(mlp_runs)

    mlp_test_metrics_by_activation: Dict[str, Dict[str, float]] = {}
    for run in mlp_runs:
        act = str(run["activation"])
        mlp_test_metrics = evaluate_model(
            run["model"], X_test, y_test, model_type="torch"
        )
        mlp_test_metrics_by_activation[act] = mlp_test_metrics
        print_metrics(f"--- Test set metrics: MLP ({act}) ---", mlp_test_metrics)

    best_mlp_act = max(
        mlp_test_metrics_by_activation,
        key=lambda a: mlp_test_metrics_by_activation[a]["accuracy"],
    )
    print_assignment_interpretation(
        dt_results,
        mlp_runs,
        dt_test_metrics["accuracy"],
        mlp_test_metrics_by_activation[best_mlp_act]["accuracy"],
        best_mlp_act,
    )

    # Plot training loss curves for each activation function
    plt.figure(figsize=(8, 5))
    for run in mlp_runs:
        plt.plot(run["train_losses"], label=f"{run['activation'].upper()} loss")
    plt.title("MLP Training Loss Curves")
    plt.xlabel("Epoch")
    plt.ylabel("CrossEntropy Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("loss_curve.png", dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
