from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
from pathlib import Path
import pandas as pd
import numpy as np
import joblib
import torch
import torch.nn as nn
from datetime import datetime
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import json
from fastapi.middleware.cors import CORSMiddleware


app = FastAPI(
    title="API Predicción Energética",
    description="Predicción mensual de producción eléctrica usando modelos GRU (por país y energía)",
    version="5.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # Permite cualquier dominio (o cambia a ["http://localhost:5173"])
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==========================
# 📁 RUTAS
# ==========================
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "data.csv"
LOG_PATH = BASE_DIR / "data" / "predictions_log.csv"
MODELS_DIR = BASE_DIR / "models"

# ==========================
# 📌 Cargar dataset
# ==========================
try:
    df_data = pd.read_csv(DATA_PATH)
    df_data["DATE"] = pd.to_datetime(df_data["TIME"], format="%B %Y", errors="coerce")
    COUNTRY_LIST = sorted(df_data["COUNTRY"].unique().tolist())
except Exception as e:
    df_data = None
    COUNTRY_LIST = []

ENERGY_LIST = ["Hydro", "Wind", "Solar", "Coal", "Natural gas"]


# ==========================
# 📌 Request / Response
# ==========================
class PredictionRequest(BaseModel):
    country: str
    energy_type: str
    last_12_values: Optional[List[float]] = None


class PredictionResponse(BaseModel):
    country: str
    energy_type: str
    predicted_value_gwh: float
    mode: str
    used_last_12_values: List[float]
    metrics: Optional[dict] = None


# ==========================
# 📌 Modelo GRU Pro
# ==========================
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

        self.bn = nn.BatchNorm1d(hidden_dim * 2)
        self.fc1 = nn.Linear(hidden_dim * 2, 64)
        self.fc2 = nn.Linear(64, 1)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        out, _ = self.gru(x)
        out = out[:, -1, :]
        out = self.bn(out)
        out = self.relu(self.fc1(out))
        out = self.dropout(out)
        out = self.fc2(out)
        return out


# ==========================
# 📌 Obtener últimos 12 valores de CSV
# ==========================
def get_last_12_from_csv(country: str, energy: str):
    df_filtered = df_data[
        (df_data["COUNTRY"] == country) &
        (df_data["PRODUCT"] == energy)
    ].sort_values("DATE")

    vals = df_filtered["VALUE"].tail(12).tolist()

    if len(vals) < 12:
        raise ValueError(f"No hay 12 valores disponibles para {country} / {energy}")

    return vals


# ==========================
# 📌 Cargar modelo + scaler
# ==========================
def load_model_and_scaler(country: str, energy: str):

    model_file = MODELS_DIR / f"{country}_gru_{energy.replace(' ', '_')}.pth"
    scaler_file = MODELS_DIR / f"{country}_scaler_{energy.replace(' ', '_')}.pkl"

    if not model_file.exists() or not scaler_file.exists():
        return None, None, False

    model = GRUPro()
    model.load_state_dict(torch.load(model_file, map_location="cpu"))
    model.eval()

    scaler = joblib.load(scaler_file)

    return model, scaler, True


# ==========================
# 📌 Cargar métricas
# ==========================
def load_metrics(country: str, energy: str):
    metrics_file = MODELS_DIR / f"{country}_metrics_{energy.replace(' ', '_')}.json"
    if metrics_file.exists():
        return json.load(open(metrics_file))
    return None


# ==========================
# 📌 Predicción GRU
# ==========================
def predict_with_gru(model, scaler, seq12):
    seq = np.array(seq12).reshape(-1, 1)
    seq_scaled = scaler.transform(seq)

    X = torch.tensor(seq_scaled, dtype=torch.float32).reshape(1, 12, 1)

    with torch.no_grad():
        pred_scaled = model(X).item()

    pred = scaler.inverse_transform([[pred_scaled]])[0][0]
    return float(pred)


# ==========================
# 📌 Logging
# ==========================
def log_prediction(country, energy, seq12, pred, mode):
    row = pd.DataFrame([{
        "timestamp": datetime.now().isoformat(),
        "country": country,
        "energy_type": energy,
        "used_last_12": ",".join(str(v) for v in seq12),
        "predicted_gwh": pred,
        "mode": mode
    }])

    LOG_PATH.parent.mkdir(exist_ok=True)

    if LOG_PATH.exists():
        row.to_csv(LOG_PATH, mode="a", header=False, index=False)
    else:
        row.to_csv(LOG_PATH, mode="w", header=True, index=False)


# =====================================================
# 📌 ENDPOINT: Predicción
# =====================================================
@app.post("/predict", response_model=PredictionResponse)
def predict(request: PredictionRequest):

    if request.country not in COUNTRY_LIST:
        raise HTTPException(400, f"País '{request.country}' no existe. Disponibles: {COUNTRY_LIST}")

    if request.energy_type not in ENERGY_LIST:
        raise HTTPException(400, f"Energía '{request.energy_type}' no soportada. Opciones: {ENERGY_LIST}")

    last12 = (
        get_last_12_from_csv(request.country, request.energy_type)
        if request.last_12_values is None
        else request.last_12_values
    )

    model, scaler, loaded = load_model_and_scaler(request.country, request.energy_type)

    if loaded:
        predicted = predict_with_gru(model, scaler, last12)
        mode = "real_model"
        metrics = load_metrics(request.country, request.energy_type)
    else:
        predicted = last12[-1] * 1.05
        mode = "demo"
        metrics = None

    log_prediction(request.country, request.energy_type, last12, predicted, mode)

    return PredictionResponse(
        country=request.country,
        energy_type=request.energy_type,
        predicted_value_gwh=predicted,
        mode=mode,
        used_last_12_values=last12,
        metrics=metrics
    )


# =====================================================
# 📌 ENTRENAMIENTO DE MODELOS
# =====================================================
def train_energy_model(country: str, energy: str):

    df = df_data[
        (df_data["COUNTRY"] == country) &
        (df_data["PRODUCT"] == energy)
    ].sort_values("DATE")

    if df.shape[0] < 20:
        return False, f"No hay suficientes datos para {country} / {energy}"

    values = df["VALUE"].values.reshape(-1, 1)

    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values)

    seq_len = 12
    X, y = [], []

    for i in range(len(scaled) - seq_len):
        X.append(scaled[i:i+seq_len])
        y.append(scaled[i+seq_len])

    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)

    loader = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(X, y),
        batch_size=16,
        shuffle=True
    )

    model = GRUPro()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()

    for epoch in range(120):
        for xb, yb in loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()

    # Guardar modelo
    torch.save(model.state_dict(), MODELS_DIR / f"{country}_gru_{energy.replace(' ', '_')}.pth")
    joblib.dump(scaler, MODELS_DIR / f"{country}_scaler_{energy.replace(' ', '_')}.pkl")

    # ==========================
    # MÉTRICAS
    # ==========================
    model.eval()
    y_pred_scaled = model(X).detach().numpy().flatten()
    y_true_scaled = y.numpy().flatten()

    y_true = scaler.inverse_transform(y_true_scaled.reshape(-1, 1)).flatten()
    y_pred = scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()

    metrics = {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MSE": float(mean_squared_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE": float(np.mean(np.abs((y_true - y_pred) / y_true))) * 100,
        "R2": float(r2_score(y_true, y_pred))
    }

    with open(MODELS_DIR / f"{country}_metrics_{energy.replace(' ', '_')}.json", "w") as f:
        json.dump(metrics, f, indent=4)

    return True, f"Modelo entrenado para {country} / {energy}"


# =====================================================
# 📌 ENDPOINT: Entrenar un modelo
# =====================================================
@app.post("/train-model/{country}/{energy}")
def train_single(country: str, energy: str):

    if country not in COUNTRY_LIST:
        raise HTTPException(400, f"País '{country}' no existe")

    if energy not in ENERGY_LIST:
        raise HTTPException(400, f"Energía '{energy}' no válida")

    ok, msg = train_energy_model(country, energy)
    return {"success": ok, "country": country, "energy": energy, "message": msg}


# =====================================================
# 📌 ENDPOINT: Entrenar TODOS los países + energías
# =====================================================
@app.post("/train-all")
def train_all():
    results = {}

    for c in COUNTRY_LIST:
        for e in ENERGY_LIST:
            ok, msg = train_energy_model(c, e)
            results[f"{c}-{e}"] = msg

    return {"success": True, "results": results}
