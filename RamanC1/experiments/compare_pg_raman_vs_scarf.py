import os
import json
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
)
from sklearn.manifold import TSNE

from scarf.model import SCARF
from scarf.loss import NTXent
from experiments.raman_dataset import load_raman_data


RESULTS_DIR = "results/comparison_pg_raman_vs_scarf"
MODELS_DIR = "models"

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)


class PGRamanMLP(nn.Module):
    def __init__(self, input_dim):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(1)


class SCARFClassifier(nn.Module):
    def __init__(self, encoder, emb_dim):
        super().__init__()

        self.encoder = encoder

        self.classifier = nn.Sequential(
            nn.Linear(emb_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
        )

    def forward(self, x):
        h = self.encoder(x)
        return self.classifier(h).squeeze(1)

    @torch.no_grad()
    def get_embeddings(self, x):
        return self.encoder(x)


def evaluate_binary_model(model, loader, device):
    model.eval()

    all_probs = []
    all_preds = []
    all_targets = []

    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            probs = torch.sigmoid(logits)
            preds = (probs >= 0.5).long()

            all_probs.extend(probs.cpu().numpy())
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y.cpu().numpy())

    all_probs = np.asarray(all_probs)
    all_preds = np.asarray(all_preds)
    all_targets = np.asarray(all_targets)

    metrics = {
        "accuracy": accuracy_score(all_targets, all_preds),
        "precision_class_1": precision_score(all_targets, all_preds, zero_division=0),
        "recall_class_1": recall_score(all_targets, all_preds, zero_division=0),
        "f1_class_1": f1_score(all_targets, all_preds, zero_division=0),
        "auroc": roc_auc_score(all_targets, all_probs),
        "auprc": average_precision_score(all_targets, all_probs),
    }

    return metrics, all_targets, all_preds, all_probs


def train_pg_raman(train_loader, test_loader, input_dim, device):
    model = PGRamanMLP(input_dim=input_dim).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    epochs = 100
    loss_history = []

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            loss = loss_fn(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        loss_history.append(avg_loss)

        if epoch % 10 == 0:
            metrics, _, _, _ = evaluate_binary_model(model, test_loader, device)
            print(
                f"[PG-Raman] Epoch {epoch:03d} | "
                f"loss={avg_loss:.4f} | "
                f"recall_1={metrics['recall_class_1']:.4f} | "
                f"f1_1={metrics['f1_class_1']:.4f} | "
                f"auroc={metrics['auroc']:.4f}"
            )

    return model, loss_history


def pretrain_scarf(scarf_model, train_x_loader, device):
    optimizer = torch.optim.Adam(scarf_model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = NTXent(temperature=0.2)

    epochs = 200
    loss_history = []

    for epoch in range(1, epochs + 1):
        scarf_model.train()
        epoch_loss = 0.0

        for batch in train_x_loader:
            x = batch[0].to(device)

            emb_anchor, emb_positive = scarf_model(x)
            loss = loss_fn(emb_anchor, emb_positive)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_x_loader)
        loss_history.append(avg_loss)

        if epoch % 20 == 0:
            print(f"[SCARF Pretrain] Epoch {epoch:03d} | loss={avg_loss:.4f}")

    return scarf_model, loss_history


def fine_tune_scarf_classifier(
    scarf_model,
    train_loader,
    test_loader,
    emb_dim,
    device,
):
    model = SCARFClassifier(
        encoder=scarf_model.encoder,
        emb_dim=emb_dim,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    epochs = 100
    loss_history = []

    for epoch in range(1, epochs + 1):
        model.train()
        epoch_loss = 0.0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            loss = loss_fn(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

        avg_loss = epoch_loss / len(train_loader)
        loss_history.append(avg_loss)

        if epoch % 10 == 0:
            metrics, _, _, _ = evaluate_binary_model(model, test_loader, device)
            print(
                f"[SCARF Fine-tune] Epoch {epoch:03d} | "
                f"loss={avg_loss:.4f} | "
                f"recall_1={metrics['recall_class_1']:.4f} | "
                f"f1_1={metrics['f1_class_1']:.4f} | "
                f"auroc={metrics['auroc']:.4f}"
            )

    return model, loss_history


def plot_loss_curves(pg_loss, scarf_pretrain_loss, scarf_finetune_loss):
    plt.figure(figsize=(8, 5))
    plt.plot(pg_loss, label="PG-Raman supervised loss")
    plt.plot(scarf_pretrain_loss, label="SCARF pretraining loss")
    plt.plot(scarf_finetune_loss, label="SCARF fine-tuning loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/loss_curves.png", dpi=300)
    plt.close()


def plot_metric_bar(metrics_df):
    selected_metrics = [
        "accuracy",
        "precision_class_1",
        "recall_class_1",
        "f1_class_1",
        "auroc",
    ]

    plot_df = metrics_df.set_index("model")[selected_metrics]

    ax = plot_df.plot(kind="bar", figsize=(10, 5))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("PG-Raman vs SCARF Classification Performance")
    plt.xticks(rotation=0)
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/metrics_bar_plot.png", dpi=300)
    plt.close()


def plot_confusion_matrix(y_true, y_pred, model_name):
    cm = confusion_matrix(y_true, y_pred)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "Rigid mode acceptable",
            "Compensation required",
        ],
    )

    display.plot(values_format="d")
    plt.title(f"Confusion Matrix: {model_name}")
    plt.tight_layout()
    filename = model_name.lower().replace(" ", "_").replace("-", "_")
    plt.savefig(f"{RESULTS_DIR}/confusion_matrix_{filename}.png", dpi=300)
    plt.close()


def plot_roc_curves(results_dict):
    plt.figure(figsize=(7, 5))

    for model_name, data in results_dict.items():
        y_true = data["y_true"]
        y_prob = data["y_prob"]

        fpr, tpr, _ = roc_curve(y_true, y_prob)
        auc = roc_auc_score(y_true, y_prob)

        plt.plot(fpr, tpr, label=f"{model_name} AUROC={auc:.3f}")

    plt.plot([0, 1], [0, 1], linestyle="--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/roc_curves.png", dpi=300)
    plt.close()


def plot_pr_curves(results_dict):
    plt.figure(figsize=(7, 5))

    for model_name, data in results_dict.items():
        y_true = data["y_true"]
        y_prob = data["y_prob"]

        precision, recall, _ = precision_recall_curve(y_true, y_prob)
        auprc = average_precision_score(y_true, y_prob)

        plt.plot(recall, precision, label=f"{model_name} AUPRC={auprc:.3f}")

    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curves")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/precision_recall_curves.png", dpi=300)
    plt.close()


def extract_embeddings(model, X_tensor, device, batch_size=256):
    model.eval()

    loader = DataLoader(TensorDataset(X_tensor), batch_size=batch_size, shuffle=False)
    embeddings = []

    with torch.no_grad():
        for batch in loader:
            x = batch[0].to(device)

            if hasattr(model, "get_embeddings"):
                emb = model.get_embeddings(x)
            else:
                emb = model.net[:-1](x)

            embeddings.append(emb.cpu().numpy())

    return np.vstack(embeddings)


def plot_tsne(embeddings, y, title, filename):
    n_samples = embeddings.shape[0]
    perplexity = min(30, max(5, n_samples // 10))

    tsne = TSNE(
        n_components=2,
        random_state=42,
        perplexity=perplexity,
        init="pca",
        learning_rate="auto",
    )

    z_2d = tsne.fit_transform(embeddings)

    plt.figure(figsize=(7, 5))
    scatter = plt.scatter(
        z_2d[:, 0],
        z_2d[:, 1],
        c=y,
        s=18,
        alpha=0.8,
    )
    plt.title(title)
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    cbar = plt.colorbar(scatter)
    cbar.set_label("Class: 0 rigid, 1 compensation")
    plt.tight_layout()
    plt.savefig(f"{RESULTS_DIR}/{filename}", dpi=300)
    plt.close()


def save_classification_report(y_true, y_pred, model_name):
    report = classification_report(
        y_true,
        y_pred,
        target_names=[
            "Rigid mode acceptable",
            "Compensation required",
        ],
        zero_division=0,
    )

    filename = model_name.lower().replace(" ", "_").replace("-", "_")
    with open(f"{RESULTS_DIR}/classification_report_{filename}.txt", "w") as f:
        f.write(report)


def main():
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # PG-Raman uses statistical + physics-guided features.
    train_pg_ds, test_pg_ds, _, pg_feature_cols = load_raman_data(feature_set="all")

    # SCARF uses statistical features only for a clean comparison method.
    train_scarf_ds, test_scarf_ds, _, scarf_feature_cols = load_raman_data(feature_set="stat")

    # The new RamanDataset emits 3D windows (N, T, C). Both baselines in this
    # comparison script are tabular models, so we flatten each window into a
    # (T*C,) feature vector and run the comparison in that flat space.
    T_pg, C_pg = train_pg_ds.seq_len, train_pg_ds.n_channels
    T_sc, C_sc = train_scarf_ds.seq_len, train_scarf_ds.n_channels

    pg_input_dim = T_pg * C_pg
    scarf_input_dim = T_sc * C_sc

    X_train_pg = torch.tensor(
        train_pg_ds.X.reshape(len(train_pg_ds), -1), dtype=torch.float32
    )
    y_train_pg = torch.tensor(train_pg_ds.y, dtype=torch.float32)
    X_test_pg = torch.tensor(
        test_pg_ds.X.reshape(len(test_pg_ds), -1), dtype=torch.float32
    )
    y_test_pg = torch.tensor(test_pg_ds.y, dtype=torch.float32)

    X_train_scarf = torch.tensor(
        train_scarf_ds.X.reshape(len(train_scarf_ds), -1), dtype=torch.float32
    )
    y_train_scarf = torch.tensor(train_scarf_ds.y, dtype=torch.float32)
    X_test_scarf = torch.tensor(
        test_scarf_ds.X.reshape(len(test_scarf_ds), -1), dtype=torch.float32
    )
    y_test_scarf = torch.tensor(test_scarf_ds.y, dtype=torch.float32)

    # SCARF's marginal corruption needs per-feature min/max in the flattened
    # space. Tile the per-channel bounds across the T timesteps of a window.
    scarf_features_low = np.tile(train_scarf_ds.channel_low, T_sc)
    scarf_features_high = np.tile(train_scarf_ds.channel_high, T_sc)

    pg_train_loader = DataLoader(
        TensorDataset(X_train_pg, y_train_pg),
        batch_size=128,
        shuffle=True,
    )
    pg_test_loader = DataLoader(
        TensorDataset(X_test_pg, y_test_pg),
        batch_size=256,
        shuffle=False,
    )

    scarf_pretrain_loader = DataLoader(
        TensorDataset(X_train_scarf),
        batch_size=128,
        shuffle=True,
    )

    scarf_train_loader = DataLoader(
        TensorDataset(X_train_scarf, y_train_scarf),
        batch_size=128,
        shuffle=True,
    )

    scarf_test_loader = DataLoader(
        TensorDataset(X_test_scarf, y_test_scarf),
        batch_size=256,
        shuffle=False,
    )

    print("\nTraining PG-Raman...")
    pg_model, pg_loss = train_pg_raman(
        train_loader=pg_train_loader,
        test_loader=pg_test_loader,
        input_dim=pg_input_dim,
        device=device,
    )

    print("\nPretraining SCARF...")
    emb_dim = 64

    scarf_model = SCARF(
        input_dim=scarf_input_dim,
        features_low=scarf_features_low,
        features_high=scarf_features_high,
        dim_hidden_encoder=emb_dim,
        num_hidden_encoder=3,
        dim_hidden_head=64,
        num_hidden_head=2,
        corruption_rate=0.6,
        dropout=0.1,
    ).to(device)

    scarf_model, scarf_pretrain_loss = pretrain_scarf(
        scarf_model=scarf_model,
        train_x_loader=scarf_pretrain_loader,
        device=device,
    )

    print("\nFine-tuning SCARF classifier...")
    scarf_classifier, scarf_finetune_loss = fine_tune_scarf_classifier(
        scarf_model=scarf_model,
        train_loader=scarf_train_loader,
        test_loader=scarf_test_loader,
        emb_dim=emb_dim,
        device=device,
    )

    print("\nEvaluating models...")
    pg_metrics, pg_y_true, pg_y_pred, pg_y_prob = evaluate_binary_model(
        pg_model,
        pg_test_loader,
        device,
    )

    scarf_metrics, scarf_y_true, scarf_y_pred, scarf_y_prob = evaluate_binary_model(
        scarf_classifier,
        scarf_test_loader,
        device,
    )

    metrics_df = pd.DataFrame(
        [
            {"model": "PG-Raman", **pg_metrics},
            {"model": "SCARF", **scarf_metrics},
        ]
    )

    metrics_path = f"{RESULTS_DIR}/metrics_pg_raman_vs_scarf.csv"
    metrics_df.to_csv(metrics_path, index=False)

    print("\nFinal Comparison")
    print(metrics_df)

    print("\nMost important metric for this problem:")
    print("Recall for class 1 = compensation required")
    print(
        "A false negative means the model predicts rigid mode is acceptable "
        "when inertial-pointing compensation is actually required."
    )

    with open(f"{RESULTS_DIR}/metrics_pg_raman_vs_scarf.json", "w") as f:
        json.dump(metrics_df.to_dict(orient="records"), f, indent=4)

    # Save classification reports.
    save_classification_report(pg_y_true, pg_y_pred, "PG-Raman")
    save_classification_report(scarf_y_true, scarf_y_pred, "SCARF")

    # Plots.
    plot_loss_curves(pg_loss, scarf_pretrain_loss, scarf_finetune_loss)
    plot_metric_bar(metrics_df)

    plot_confusion_matrix(pg_y_true, pg_y_pred, "PG-Raman")
    plot_confusion_matrix(scarf_y_true, scarf_y_pred, "SCARF")

    results_dict = {
        "PG-Raman": {
            "y_true": pg_y_true,
            "y_prob": pg_y_prob,
        },
        "SCARF": {
            "y_true": scarf_y_true,
            "y_prob": scarf_y_prob,
        },
    }

    plot_roc_curves(results_dict)
    plot_pr_curves(results_dict)

    # t-SNE plots similar to the SCARF example. Reuse the flattened test
    # tensors built earlier so both models see (B, T*C) inputs.
    pg_embeddings = extract_embeddings(pg_model, X_test_pg, device)
    scarf_embeddings = extract_embeddings(scarf_classifier, X_test_scarf, device)

    plot_tsne(
        embeddings=pg_embeddings,
        y=pg_y_true,
        title="t-SNE of PG-Raman Learned Features",
        filename="tsne_pg_raman.png",
    )

    plot_tsne(
        embeddings=scarf_embeddings,
        y=scarf_y_true,
        title="t-SNE of SCARF Embeddings",
        filename="tsne_scarf.png",
    )

    torch.save(pg_model.state_dict(), f"{MODELS_DIR}/pg_raman_comparison.pt")
    torch.save(scarf_classifier.state_dict(), f"{MODELS_DIR}/scarf_comparison_classifier.pt")

    print(f"\nSaved metrics and plots to: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
