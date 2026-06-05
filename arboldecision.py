# Arbol de decision - Transporte Manizales
# Actividad 4 - Metodos Supervisados
# Corporacion Universitaria Iberoamericana

# Este programa usa un arbol de decision para predecir
# si un viaje va a ser Rapido, Normal o Demorado
# segun la hora, el dia y cuantos pasajeros hay

import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import LabelEncoder


print("=" * 50)
print("  SISTEMA DE TRANSPORTE - MANIZALES")
print("  Modelo: Arbol de Decision")
print("=" * 50)

datos = pd.read_csv("datasetviajes.csv")
print(f"\nDatos cargados: {len(datos)} registros")
print(f"Columnas: {list(datos.columns)}")
print("\nPrimeras 5 filas:")
print(datos.head())


print("\n" + "-" * 50)
print("Preparando los datos...")

le_dia = LabelEncoder()
le_origen = LabelEncoder()
le_destino = LabelEncoder()
le_estado = LabelEncoder()

datos["dia_num"]     = le_dia.fit_transform(datos["dia_semana"])
datos["origen_num"]  = le_origen.fit_transform(datos["origen"])
datos["destino_num"] = le_destino.fit_transform(datos["destino"])
datos["estado_num"]  = le_estado.fit_transform(datos["estado"])

print("Codificacion de estados:")
for i, clase in enumerate(le_estado.classes_):
    print(f"  {i} = {clase}")



X = datos[["hora", "dia_num", "origen_num", "destino_num", "pasajeros"]]
y = datos["estado_num"]


X_entrenamiento, X_prueba, y_entrenamiento, y_prueba = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print(f"\nDatos de entrenamiento: {len(X_entrenamiento)} registros")
print(f"Datos de prueba:        {len(X_prueba)} registros")


print("\n" + "-" * 50)
print("Entrenando el arbol de decision...")

modelo = DecisionTreeClassifier(max_depth=4, random_state=42)
modelo.fit(X_entrenamiento, y_entrenamiento)

print("Entrenamiento completado.")


predicciones = modelo.predict(X_prueba)
exactitud = accuracy_score(y_prueba, predicciones)

print("\n" + "-" * 50)
print("Resultados del modelo:")
print(f"  Exactitud: {round(exactitud * 100, 1)}%")
print("\nReporte detallado:")
print(classification_report(
    y_prueba, predicciones,
    target_names=le_estado.classes_,
    zero_division=0
))


print("-" * 50)
print("Que tan importante fue cada variable para el modelo:")
nombres = ["Hora", "Dia de la semana", "Origen", "Destino", "Pasajeros"]
importancias = modelo.feature_importances_
for nombre, importancia in sorted(zip(nombres, importancias), key=lambda x: -x[1]):
    barra = "#" * int(importancia * 30)
    print(f"  {nombre:<20} {barra} {round(importancia * 100, 1)}%")


print("\n" + "-" * 50)
print("Ejemplos de prediccion:")

ejemplos = [
    {"hora": 7,  "dia": "Lunes",    "origen": "Cable Aereo", "destino": "Universidad", "pasajeros": 130},
    {"hora": 14, "dia": "Domingo",  "origen": "Centro",      "destino": "Palermo",     "pasajeros": 25},
    {"hora": 18, "dia": "Viernes",  "origen": "Fundadores",  "destino": "La Enea",     "pasajeros": 155},
    {"hora": 10, "dia": "Sabado",   "origen": "Chipre",      "destino": "Millan",      "pasajeros": 40},
]

for ej in ejemplos:

    dia_n     = le_dia.transform([ej["dia"]])[0]     if ej["dia"]     in le_dia.classes_     else 0
    origen_n  = le_origen.transform([ej["origen"]])[0]  if ej["origen"]  in le_origen.classes_  else 0
    destino_n = le_destino.transform([ej["destino"]])[0] if ej["destino"] in le_destino.classes_ else 0

    entrada = [[ej["hora"], dia_n, origen_n, destino_n, ej["pasajeros"]]]
    pred_num = modelo.predict(entrada)[0]
    pred_txt = le_estado.inverse_transform([pred_num])[0]

    print(f"  {ej['hora']}h {ej['dia']:<10} | {ej['origen']:<12} -> {ej['destino']:<12} | {ej['pasajeros']} pasajeros => {pred_txt}")

print("\n" + "=" * 50)
