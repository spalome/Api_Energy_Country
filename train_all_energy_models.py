import pandas as pd
import numpy as np
import json
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "data.csv"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

COUNTRY = "Chile"

ENERGIES = ["Hydro", "Wind", "Solar", "Coal", "Natural gas"]

# Modelo GRU
class GRUModel(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=32, num_layers=2):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        out = out[:, -1, :]
        out = self.fc(out)
        return out

def calculate_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mse),
        "RMSE": float(np.sqrt(mse)),
        "MAPE": float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100),
        "R2": float(r2_score(y_true, y_pred))
    }

print("\n📌 Cargando dataset…")
df = pd.read_csv(DATA_PATH)
df["DATE"] = pd.to_datetime(df["TIME"], format="%B %Y", errors="coerce")

for ENERGY in ENERGIES:
    print("\n==============================")
    print(f" ENTRENANDO MODELO PARA: {ENERGY}")
    print("==============================")

    df_energy = df[(df["COUNTRY"] == COUNTRY) & (df["PRODUCT"] == ENERGY)].sort_values("DATE")

    if len(df_energy) < 20:
        print(f"⚠ No hay suficientes datos para {ENERGY}. Saltando.")
        continue

    values = df_energy["VALUE"].values.reshape(-1, 1)

    # Escalado
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values)

    # Secuencias
    X, y = [], []
    seq_len = 12
    for i in range(len(scaled) - seq_len):
        X.append(scaled[i:i + seq_len])
        y.append(scaled[i + seq_len])

    X = np.array(X)
    y = np.array(y)

    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)

    dataset = torch.utils.data.TensorDataset(X_tensor, y_tensor)
    loader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=True)

    # Modelo
    model = GRUModel()
    opt = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()

    # Entrenamiento
    for epoch in range(50):
        for xb, yb in loader:
            opt.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()

    # Predicciones del modelo entrenado (para métricas)
    with torch.no_grad():
        preds = model(X_tensor).numpy().flatten()
    y_true = y.flatten()
    y_pred = preds

    # Guardar modelo, scaler y métricas
    torch.save(model.state_dict(), MODELS_DIR / f"gru_{ENERGY.replace(' ', '_')}.pth")
    joblib.dump(scaler, MODELS_DIR / f"scaler_{ENERGY.replace(' ', '_')}.pkl")

    metrics = calculate_metrics(y_true, y_pred)
    with open(MODELS_DIR / f"metrics_{ENERGY.replace(' ', '_')}.json", "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"✔ Modelo y métricas guardadas para {ENERGY}")

print("\n🎉 ENTRENAMIENTO COMPLETO 🎉")
