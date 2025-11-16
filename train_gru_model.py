import pandas as pd
import numpy as np
import joblib
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

# ==========================
# CONFIG
# ==========================
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "data.csv"
MODEL_PATH = BASE_DIR / "models" / "gru_model.pth"
SCALER_PATH = BASE_DIR / "models" / "scaler.pkl"

COUNTRY = "Chile"
ENERGY = "Hydro"  # Puedes cambiar o entrenar modelos separados por energía

# ==========================
# 1. Cargar datos
# ==========================
df = pd.read_csv(DATA_PATH)

# Crear columna DATE a partir de TIME (ej: "January 2010")
df["DATE"] = pd.to_datetime(df["TIME"], format="%B %Y", errors="coerce")

# Filtrar por país + tipo de energía
df = df[(df["COUNTRY"] == COUNTRY) & (df["PRODUCT"] == ENERGY)]

# Validación
if df.empty:
    raise ValueError(f"No existen datos para {COUNTRY} - {ENERGY}")

# Ordenar cronológicamente
df = df.sort_values("DATE")

# Tomar la columna objetivo
values = df["VALUE"].values.reshape(-1, 1)

# ==========================
# 2. Escalado
# ==========================
scaler = MinMaxScaler()
values_scaled = scaler.fit_transform(values)

# Guardar scaler
SCALER_PATH.parent.mkdir(exist_ok=True)
joblib.dump(scaler, SCALER_PATH)
print(f"Scaler guardado en: {SCALER_PATH}")

# ==========================
# 3. Crear secuencias de 12 meses
# ==========================
def create_sequences(data, seq_len=12):
    xs, ys = [], []
    for i in range(len(data) - seq_len):
        x = data[i:i+seq_len]
        y = data[i+seq_len]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys)

X, y = create_sequences(values_scaled)

# Convertir a tensores
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)

loader = DataLoader(torch.utils.data.TensorDataset(X, y), batch_size=16, shuffle=True)

# ==========================
# 4. Definir Modelo GRU
# ==========================
class GRUModel(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=32, num_layers=2):
        super().__init__()
        self.gru = nn.GRU(input_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        out, _ = self.gru(x)
        out = out[:, -1, :]  # último valor de la secuencia
        out = self.fc(out)
        return out

model = GRUModel()

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# ==========================
# 5. Entrenamiento
# ==========================
EPOCHS = 50
print("Entrenando modelo GRU...")

for epoch in range(EPOCHS):
    for X_batch, y_batch in loader:
        optimizer.zero_grad()
        outputs = model(X_batch)
        loss = criterion(outputs, y_batch)
        loss.backward()
        optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f"Epoch {epoch+1}/{EPOCHS} - Loss: {loss.item():.6f}")

# ==========================
# 6. Guardar modelo
# ==========================
MODEL_PATH.parent.mkdir(exist_ok=True)
torch.save(model, MODEL_PATH)
print(f"Modelo GRU guardado en: {MODEL_PATH}")
