import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from scarf.model import TimeSeriesSCARF
from scarf.loss import NTXent
from experiments.raman_dataset import load_raman_data


class TimeSeriesSCARFClassifier(nn.Module):
    """Classifier head on top of a frozen-or-finetuned time-series encoder.

    Encoder output: (B, emb_dim) after global average pool.
    """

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
        # x: (B, T, C)
        h = self.encoder(x)              # (B, emb_dim)
        return self.classifier(h).squeeze(1)


def evaluate(model, loader, device):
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

    results = {
        "accuracy": accuracy_score(all_targets, all_preds),
        "precision": precision_score(all_targets, all_preds, zero_division=0),
        "recall": recall_score(all_targets, all_preds, zero_division=0),
        "f1": f1_score(all_targets, all_preds, zero_division=0),
        "auroc": roc_auc_score(all_targets, all_probs),
    }

    return results


def pretrain_scarf(model, train_x_loader, device, epochs=200, lr=1e-3, weight_decay=1e-4, temperature=0.2):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = NTXent(temperature=temperature)

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for x in train_x_loader:
            if isinstance(x, (list, tuple)):
                x = x[0]

            x = x.to(device)              # (B, T, C)

            z1, z2 = model(x)
            loss = loss_fn(z1, z2)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if epoch % 20 == 0:
            print(f"SCARF pretrain epoch {epoch:03d} | loss {total_loss:.4f}")

    return model


def fine_tune_classifier(scarf_model, train_loader, test_loader, device, epochs=100):
    emb_dim = scarf_model.emb_dim

    model = TimeSeriesSCARFClassifier(
        encoder=scarf_model.encoder,
        emb_dim=emb_dim,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.BCEWithLogitsLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)

            logits = model(x)
            loss = loss_fn(logits, y)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if epoch % 10 == 0:
            results = evaluate(model, test_loader, device)
            print(
                f"Fine-tune epoch {epoch:03d} | "
                f"loss {total_loss:.4f} | "
                f"F1 {results['f1']:.4f} | "
                f"Recall {results['recall']:.4f} | "
                f"AUROC {results['auroc']:.4f}"
            )

    return model


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds, test_ds, scaler, feature_cols = load_raman_data(feature_set="stat")

    X_train = torch.tensor(train_ds.X, dtype=torch.float32)    # (N_train, T, C)
    y_train = torch.tensor(train_ds.y, dtype=torch.float32)

    X_test = torch.tensor(test_ds.X, dtype=torch.float32)
    y_test = torch.tensor(test_ds.y, dtype=torch.float32)

    train_x_loader = DataLoader(
        TensorDataset(X_train),
        batch_size=128,
        shuffle=True,
    )

    train_loader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=128,
        shuffle=True,
    )

    test_loader = DataLoader(
        TensorDataset(X_test, y_test),
        batch_size=256,
        shuffle=False,
    )

    scarf_model = TimeSeriesSCARF(
        n_channels=train_ds.n_channels,
        seq_len=train_ds.seq_len,
        emb_dim=64,
        conv_channels=64,
        kernel_size=5,
        num_conv_blocks=3,
        dim_hidden_head=64,
        num_hidden_head=2,
        dropout=0.1,
        # Augmentation settings (tune these on your data)
        jitter_sigma=0.05,
        scale_min=0.9,
        scale_max=1.1,
        mask_ratio=0.15,
        p_jitter=0.8,
        p_scale=0.5,
        p_mask=0.5,
    ).to(device)

    scarf_model = pretrain_scarf(scarf_model, train_x_loader, device)

    torch.save(scarf_model.state_dict(), "models/scarf_encoder_pretrained.pt")

    classifier_model = fine_tune_classifier(
        scarf_model,
        train_loader,
        test_loader,
        device,
    )

    final_results = evaluate(classifier_model, test_loader, device)

    print("\nFinal SCARF (time-series) Results")
    for k, v in final_results.items():
        print(f"{k}: {v:.4f}")

    torch.save(classifier_model.state_dict(), "models/scarf_binary_classifier.pt")


if __name__ == "__main__":
    main()
