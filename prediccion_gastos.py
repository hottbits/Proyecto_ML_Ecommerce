import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# 1. CARGA Y SIMULACIÓN DE DATOS (Mínimo 100 registros)
np.random.seed(42)
n_samples = 500
data = {
    'Edad': np.random.randint(18, 70, n_samples),
    'Tiempo_Sitio_Min': np.random.uniform(5, 60, n_samples),
    'Dispositivo': np.random.choice(['Móvil', 'PC', 'Tablet'], n_samples),
    'Gasto_Historico': np.random.uniform(50, 2000, n_samples)
}
# La variable objetivo 'Monto_Compra' depende de las otras con algo de ruido
df = pd.DataFrame(data)
df['Monto_Compra'] = (df['Edad'] * 2.5) + (df['Tiempo_Sitio_Min'] * 10) + (df['Gasto_Historico'] * 0.1) + np.random.normal(0, 50, n_samples)

# 2. PREPROCESAMIENTO (Lección 3)
# Codificación de variables categóricas
le = LabelEncoder()
df['Dispositivo'] = le.fit_transform(df['Dispositivo'])

# División en entrenamiento y prueba (Lección 2)
X = df.drop('Monto_Compra', axis=1)
y = df['Monto_Compra']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Escalamiento de datos
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 3. ENTRENAMIENTO Y COMPARACIÓN DE MODELOS (Lección 4 y 8)
# Modelo 1: Regresión Lineal
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
y_pred_lr = lr.predict(X_test_scaled)

# Modelo 2: Gradient Boosting (Avanzado)
gbr = GradientBoostingRegressor(random_state=42)
gbr.fit(X_train_scaled, y_train)
y_pred_gbr = gbr.predict(X_test_scaled)

# 4. EVALUACIÓN DE MÉTRICAS (Lección 6)
def evaluar_modelo(y_true, y_pred, nombre):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2 = r2_score(y_true, y_pred)
    print(f"--- {nombre} ---")
    print(f"MAE: {mae:.2f} | RMSE: {rmse:.2f} | R2: {r2:.4f}\n")

evaluar_modelo(y_test, y_pred_lr, "Regresión Lineal")
evaluar_modelo(y_test, y_pred_gbr, "Gradient Boosting")

# 5. VISUALIZACIÓN DE RESULTADOS
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred_gbr, alpha=0.5, color='purple')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
plt.title('Predicción vs Valor Real (Gradient Boosting)')
plt.xlabel('Valor Real')
plt.ylabel('Predicción')
plt.savefig('comparacion_predicciones.png')
plt.show()