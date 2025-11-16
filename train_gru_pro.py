import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import json
from pathlib import Path

# ============================
# RUTAS
# ============================
BASE = Path(__file__).resolve().parent
DATA = BASE / "data" / "data.csv"
MODELS = BASE / "models"
MODELS.mkdir(exist_ok=True)

COUNTRY = "Chile"
SEQ_LEN = 12

ENERGIES = ["Hydro", "Wind", "Solar", "Coal", "Natural gas"]

# ============================
# MODELO GRU PRO
# ============================
class GRUPro(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=128, num_layers=3):
        super().__init__()

        self.gru = nn.GRU(
            input_dim,
            hidden_dim,
            num_layers,
            batch_first=True,
            dropout=0.25,
            bidirectional=True
        )

        self.fc1 = nn.Linear(hidden_dim * 2, 64)
        self.fc2 = nn.Linear(64, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        out, _ = self.gru(x)
        out = out[:, -1, :]      # último paso temporal
        out = self.relu(self.fc1(out))
        out = self.fc2(out)
        return out

# ============================
# CREAR SECUENCIAS
# ============================
def create_sequences(data, seq_len=12):
    X, y = [], []
    for i in range(len(data) - seq_len):
        X.append(data[i:i+seq_len])
        y.append(data[i+seq_len])
    return np.array(X), np.array(y)

# ============================
# ENTRENAR POR ENERGÍA
# ============================
df = pd.read_csv(DATA)
df["DATE"] = pd.to_datetime(df["TIME"], format="%B %Y", errors="coerce")

for ENERGY in ENERGIES:

    print("\n====================================")
    print(f" ENTRENANDO MODELO PARA: {ENERGY}")
    print("====================================")

    df_e = df[(df["COUNTRY"] == COUNTRY) & (df["PRODUCT"] == ENERGY)].sort_values("DATE")

    if len(df_e) < 60:
        print(f"⚠ No se puede entrenar {ENERGY}: muy pocos datos.")
        continue

    values = df_e["VALUE"].values.reshape(-1, 1)

    # Normalización
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values)

    # Secuencias
    X, y = create_sequences(scaled, SEQ_LEN)

    # Train / Test (80/20)
    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Tensores
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)
    X_test = torch.tensor(X_test, dtype=torch.float32)
    y_test = torch.tensor(y_test, dtype=torch.float32)

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=16, shuffle=True)

    # Modelo
    model = GRUPro()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()

    best_loss = float("inf")
    patience = 20
    wait = 0

    print("Entrenando modelo...")

    for epoch in range(200):  # más epochs = mejor modelo
        model.train()
        for xb, yb in train_loader:
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()

        # VALIDACIÓN
        model.eval()
        with torch.no_grad():
            pred_test = model(X_test).numpy()
        valid_loss = mean_squared_error(y_test, pred_test)

        print(f"Epoch {epoch+1} | Train Loss={loss.item():.6f} | Val Loss={valid_loss:.6f}")

        # EARLY STOPPING
        if valid_loss < best_loss:
            best_loss = valid_loss
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                print("⏳ Early stopping activado")
                break

    # GUARDAR MODELO
    torch.save(model.state_dict(), MODELS / f"gru_{ENERGY.replace(' ', '_')}.pth")
    joblib.dump(scaler, MODELS / f"scaler_{ENERGY.replace(' ', '_')}.pkl")

    # ============================
    # MÉTRICAS REALES
    # ============================
    pred_unscaled = scaler.inverse_transform(pred_test)
    y_test_unscaled = scaler.inverse_transform(y_test.numpy())

    metrics = {
        "MAE": float(mean_absolute_error(y_test_unscaled, pred_unscaled)),
        "MSE": float(mean_squared_error(y_test_unscaled, pred_unscaled)),
        "RMSE": float(np.sqrt(mean_squared_error(y_test_unscaled, pred_unscaled))),
        "MAPE": float(np.mean(np.abs((y_test_unscaled - pred_unscaled) / y_test_unscaled)) * 100),
        "R2": float(r2_score(y_test_unscaled, pred_unscaled)),
    }

    with open(MODELS / f"metrics_{ENERGY.replace(' ', '_')}.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"✔ Modelo y métricas guardadas para {ENERGY}")
