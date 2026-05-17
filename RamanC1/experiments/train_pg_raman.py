import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from experiments.raman_dataset import load_raman_data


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


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_ds, test_ds, scaler, feature_cols = load_raman_data(feature_set="all")

    train_loader = DataLoader(train_ds, batch_size=128, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)

    model = PGRamanMLP(input_dim=train_ds.shape[1]).to(device)

    loss_fn = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    epochs = 100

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
                f"Epoch {epoch:03d} | "
                f"Loss {total_loss:.4f} | "
                f"F1 {results['f1']:.4f} | "
                f"Recall {results['recall']:.4f} | "
                f"AUROC {results['auroc']:.4f}"
            )

    final_results = evaluate(model, test_loader, device)

    print("\nFinal PG-Raman Results")
    for k, v in final_results.items():
        print(f"{k}: {v:.4f}")

    torch.save(model.state_dict(), "models/pg_raman_mlp.pt")


if __name__ == "__main__":
    main()
