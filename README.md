# 🤖 Predicción Inteligente de Gasto en E-commerce

Este proyecto desarrolla un modelo de **Aprendizaje de Máquina Supervisado** para predecir el monto de compra de los usuarios en una plataforma de e-commerce basándose en su perfil demográfico y comportamiento de navegación.

## 🚀 Objetivo
Construir un pipeline de Machine Learning que permita estimar el gasto de los clientes para optimizar campañas de marketing personalizadas.

## 🛠️ Tecnologías y Librerías
* **Python 3.13**
* **Scikit-Learn:** Preprocesamiento, modelos de regresión y métricas.
* **Pandas & NumPy:** Manipulación de datos y simulaciones.
* **Matplotlib & Seaborn:** Visualización de resultados y correlaciones.

## 📊 Fases del Proyecto
1. **Preprocesamiento:** Codificación de variables categóricas (`LabelEncoder`) y escalamiento de datos (`StandardScaler`).
2. **Modelado:** Comparación entre Regresión Lineal y Gradient Boosting Regressor.
3. **Validación:** Uso de **K-Fold Cross Validation** para asegurar la estabilidad del modelo.
4. **Evaluación:** Medición de precisión mediante MAE, RMSE y R².

## 📈 Resultados
El modelo final (Gradient Boosting) permite identificar con alta precisión los patrones de gasto, logrando un R² que valida la capacidad predictiva del algoritmo frente a datos no vistos.
