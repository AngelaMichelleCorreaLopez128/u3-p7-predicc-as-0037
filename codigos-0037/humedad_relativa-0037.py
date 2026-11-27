# =====================================================
# CÓDIGO 2: Predicción de HUMEDAD RELATIVA (%) a partir de DÍAS
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================
print("Angela Correa NC = 0037")
# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ CREAR LOS DATOS (30 días de medición)
np.random.seed(7)
dias = np.arange(1, 31).reshape(-1, 1)  # días 1 a 30

# Humedad relativa base: empieza en 55% y sube ~0.8% por día + ruido
humedad = 55 + 0.8 * dias.flatten() + np.random.normal(0, 2.5, 30)

datos = pd.DataFrame({
    'Dia': dias.flatten(),
    'Humedad_Relativa_%': humedad
})

print("📊 Primeros 5 días registrados:")
print(datos.head())

# 3️⃣ SEPARAR ENTRENAMIENTO Y PRUEBA
X = datos[['Dia']]
y = datos['Humedad_Relativa_%']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=7
)

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5️⃣ PREDECIR
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 MSE: {mse:.2f}")
print(f"📈 R²: {r2:.3f}")
print(f"📐 Fórmula: Humedad Relativa = {modelo.intercept_:.2f} + {modelo.coef_[0]:.3f} * Día")

# 7️⃣ PREDECIR DÍAS FUTUROS (31 al 40)
dias_futuros = np.arange(31, 41).reshape(-1, 1)
humedad_futura = modelo.predict(dias_futuros)

print("\n🔮 Predicción de humedad relativa para los próximos 10 días:")
for d, h in zip(dias_futuros.flatten(), humedad_futura):
    print(f"   Día {d:2d} → {h:.2f} %")

# 8️⃣ VISUALIZAR
plt.figure(figsize=(11, 6))
sns.set_theme(style="whitegrid")

# Datos históricos
sns.scatterplot(x=X_train['Dia'], y=y_train,
                color='dodgerblue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Dia'], y=y_test,
                color='crimson', s=100, marker='X', label='Prueba')

# Línea de tendencia histórica
x_linea = np.arange(1, 31).reshape(-1, 1)
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Modelo (histórico)')

# Predicción futura (zona punteada)
plt.plot(dias_futuros, humedad_futura, color='purple',
         linewidth=2, linestyle='--', marker='o', label='Predicción futura')

plt.title('💧 Predicción de Humedad Relativa a partir de los Días 0037', fontsize=14, fontweight='bold')
plt.xlabel('Día')
plt.ylabel('Humedad Relativa (%)')
plt.legend()
plt.tight_layout()
plt.show()
print("Angela Correa NC = 0037")