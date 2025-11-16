import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# ==========================
# CONFIG
# ==========================
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "data.csv"
MODELS_DIR = BASE_DIR / "models"
MODELS_DIR.mkdir(exist_ok=True)

COUNTRY = "Chile"

ENERGY_TYPES = [
    "Hydro",
    "Wind",
    "Solar",
    "Coal",
    "Natural gas"
]

# ==========================
# Modelo GRU
# ==========================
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

# ==========================
# Crear secuencias
# ==========================
def create_sequences(data, seq_len=12):
    xs, ys = [], []
    for i in range(len(data) - seq_len):
        xs.append(data[i:i+seq_len])
        ys.append(data[i+seq_len])
    return np.array(xs), np.array(ys)

# ==========================
# Cargar dataset
# ==========================
df = pd.read_csv(DATA_PATH)

df["DATE"] = pd.to_datetime(df["TIME"], format="%B %Y", errors="coerce")
if df["DATE"].isna().all():
    raise ValueError("ERROR: No se pudo convertir TIME → DATE.")

# ==========================
# ENTRENAR MODELOS
# ==========================
for ENERGY in ENERGY_TYPES:

    print("\n===============================")
    print(f" ENTRENANDO MODELO PARA: {ENERGY}")
    print("===============================")

    df_energy = df[
        (df["COUNTRY"] == COUNTRY) &
        (df["PRODUCT"] == ENERGY)
    ].sort_values("DATE")

    if df_energy.empty:
        print(f"⚠ No hay datos para energía: {ENERGY}")
        continue

    values = df_energy["VALUE"].values.reshape(-1, 1)

    scaler = MinMaxScaler()
    values_scaled = scaler.fit_transform(values)

    joblib.dump(scaler, MODELS_DIR / f"scaler_{ENERGY.replace(' ', '_')}.pkl")

    # Secuencias
    X, y = create_sequences(values_scaled)

    # Dividir Train/Test (80/20)
    split = int(len(X) * 0.80)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    # Convertir a tensores
    X_train = torch.tensor(X_train, dtype=torch.float32)
    y_train = torch.tensor(y_train, dtype=torch.float32)

    X_test_tensor = torch.tensor(X_test, dtype=torch.float32)

    loader = DataLoader(torch.utils.data.TensorDataset(X_train, y_train), batch_size=16, shuffle=True)

    # Modelo
    model = GRUModel()
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    EPOCHS = 50
    print(f"Entrenando {ENERGY}...")

    for epoch in range(EPOCHS):
        for X_batch, y_batch in loader:
            optimizer.zero_grad()
            y_pred = model(X_batch)
            loss = criterion(y_pred, y_batch)
            loss.backward()
            optimizer.step()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {loss.item():.6f}")

    # ==========================
    #  PREDICCIÓN PARA MÉTRICAS
    # ==========================
    with torch.no_grad():
        y_pred_test = model(X_test_tensor).numpy().flatten()

    y_test_raw = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    y_pred_raw = scaler.inverse_transform(y_pred_test.reshape(-1, 1)).flatten()

    # ==========================
    #  CÁLCULO DE MÉTRICAS
    # ==========================
    mae = mean_absolute_error(y_test_raw, y_pred_raw)
    mse = mean_squared_error(y_test_raw, y_pred_raw)
    rmse = np.sqrt(mse)
    mape = np.mean(np.abs((y_test_raw - y_pred_raw) / y_test_raw)) * 100
    r2 = r2_score(y_test_raw, y_pred_raw)

    metrics = {
        "MAE": float(mae),
        "MSE": float(mse),
        "RMSE": float(rmse),
        "MAPE": float(mape),
        "R2": float(r2)
    }

    # Guardar métricas
    metrics_path = MODELS_DIR / f"metrics_{ENERGY.replace(' ', '_')}.json"
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)

    print(f"✔ Métricas guardadas en: {metrics_path}")

    # Guardar modelo
    torch.save(model.state_dict(), MODELS_DIR / f"gru_{ENERGY.replace(' ', '_')}.pth")

    print(f"✔ Modelo guardado para {ENERGY}")

print("\n🎉 ENTRENAMIENTO COMPLETO 🎉")

