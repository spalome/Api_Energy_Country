Predicción Energética — API + Frontend
Sistemas de predicción GRU para energía en Chile, Argentina, Brasil y Colombia
Tecnologías utilizadas

Backend: FastAPI + Python + GRU (PyTorch)

Frontend: React + Vite + TailwindCSS

Machine Learning: GRU, MinMaxScaler, métricas MAE / MSE / RMSE / MAPE / R²

Infraestructura: Uvicorn
<!-- ----------- -->
Instalación y ejecución del Backend (API)

python -m venv env

Windows

env\Scripts\activate

Linux/Mac

source env/bin/activate

Instalar dependencias

pip install -r requirements.txt

Ejecutar API

uvicorn main:app --reload

<!-- -------------- -->
Entrenar modelos GRU
Entrenar todos los modelos para todos los países:

Método POST:

POST http://127.0.0.1:8000/train-all


Ejemplo de respuesta:

{
  "success": true,
  "results": {
    "Chile-Hydro": "Modelo entrenado correctamente",
    "Brazil-Wind": "Modelo entrenado correctamente",
    "Argentina-Solar": "Modelo entrenado correctamente"
  }
}

Realizar predicción
Endpoint:
POST /predict


Ejemplo:

{
  "country": "Brazil",
  "energy_type": "Wind"
}


Respuesta:

Valor predicho

12 últimos valores usados

Métricas reales

Modo del modelo (demo o real)