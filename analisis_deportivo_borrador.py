# Ciencia de Datos - borrador reproducible, pendiente de ejecución y revisión
# Requiere Python 3.10+, pandas 2+, numpy, matplotlib, scikit-learn y openpyxl.
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import mean_absolute_error, r2_score

base = Path(__file__).resolve().parent
origen = base / "rendimiento_deportivo_bruto_SET_C.csv"
salida = base / "resultados_ciencia_datos"
salida.mkdir(exist_ok=True)
raw = pd.read_csv(origen, encoding="utf-8-sig", dtype=str, keep_default_na=False)
raw.columns = raw.columns.str.strip()
df = raw.apply(lambda s: s.str.strip().replace({"": np.nan, "NA": np.nan, "N/A": np.nan, "null": np.nan}))
duplicados_exactos = int(df.duplicated().sum())
df = df.drop_duplicates().copy()
ids_conflictivos = int(df["id_registro"].duplicated(keep=False).sum())
categorias = ["deporte", "categoria", "sede"]
df[categorias] = df[categorias].apply(lambda s: s.str.strip().str.casefold())
df["deporte"] = df["deporte"].str.normalize("NFD").str.replace(r"[\u0300-\u036f]", "", regex=True)
df["fecha_entrenamiento"] = pd.to_datetime(df["fecha_entrenamiento"], format="mixed", dayfirst=True, errors="coerce")
hora = pd.to_datetime(df["hora_entrenamiento"], format="%H:%M", errors="coerce")
hora = hora.fillna(pd.to_datetime(df["hora_entrenamiento"], format="%H:%M:%S", errors="coerce"))
df["hora_entrenamiento"] = hora.dt.strftime("%H:%M")
numeros = ["duracion_min", "frecuencia_semanal", "carga_percibida"]
horas = df["duracion_min"].str.contains("h", case=False, na=False)
df[numeros] = df[numeros].apply(lambda s: pd.to_numeric(s.str.replace(",", ".").str.extract(r"([-+]?\d*\.?\d+)", expand=False), errors="coerce"))
df.loc[horas, "duracion_min"] *= 60
df[numeros] = df[numeros].mask(df[numeros] < 0)
df.loc[df["duracion_min"] == 0, "duracion_min"] = np.nan
resumen = df[numeros].describe().T
q1, q3 = df[numeros].quantile(.25), df[numeros].quantile(.75)
inferior, superior = q1 - 1.5*(q3-q1), q3 + 1.5*(q3-q1)
banderas = df[numeros].lt(inferior) | df[numeros].gt(superior)
banderas.columns = [c + "_atipico" for c in numeros]
df = pd.concat([df, banderas], axis=1)
limites = pd.DataFrame({"Q1": q1, "Q3": q3, "inferior": inferior, "superior": superior})
auditoria = pd.DataFrame({"faltantes": df.isna().sum()})
correlacion = df[numeros].corr()
limites["atipicos"] = banderas.sum().values
calidad = pd.Series({"filas_brutas": len(raw), "duplicados_exactos": duplicados_exactos, "ids_conflictivos": ids_conflictivos})
df.to_csv(salida / "datos_procesados.csv", index=False, encoding="utf-8-sig")
# Regresion exploratoria; la imputacion se ajusta solo al entrenamiento.
m = df.dropna(subset=["carga_percibida"]).copy()
X = m[["duracion_min", "frecuencia_semanal"]]
y = m["carga_percibida"]
grupos = m["id_registro"].fillna("sin_id_" + m.index.to_series().astype(str))
train, test = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=42).split(X, y, grupos))
imputa = SimpleImputer(strategy="median")
rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=2, random_state=42)
modelo = Pipeline([("imputa", imputa), ("rf", rf)])
modelo.fit(X.iloc[train], y.iloc[train])
pred = modelo.predict(X.iloc[test])
metricas = pd.Series({"n_train": len(train), "n_test": len(test)}, dtype=float)
metricas["MAE"] = mean_absolute_error(y.iloc[test], pred)
metricas["R2"] = r2_score(y.iloc[test], pred)
metricas["MAE_base"] = mean_absolute_error(y.iloc[test], np.full(len(test), y.iloc[train].median()))
predicciones = m[["id_registro"]].iloc[test].copy()
predicciones["observado"] = y.iloc[test]
predicciones["estimado"] = pred
# Salida para revision: datos y resumenes en hojas separadas.
w = pd.ExcelWriter(salida / "analisis.xlsx", engine="openpyxl")
df.to_excel(w, sheet_name="datos", index=False)
resumen.to_excel(w, sheet_name="descriptivos")
limites.to_excel(w, sheet_name="iqr")
correlacion.to_excel(w, sheet_name="correlaciones")
auditoria.to_excel(w, sheet_name="faltantes")
calidad.to_excel(w, sheet_name="calidad")
metricas.to_excel(w, sheet_name="metricas")
predicciones.to_excel(w, sheet_name="predicciones", index=False)
df.groupby("deporte")[numeros].mean().to_excel(w, sheet_name="deportes")
w.close()
# Visualizaciones descriptivas; los valores atipicos se conservan.
import seaborn as sns
import plotly.express as px
import matplotlib.pyplot as plt
plt.figure(figsize=(9, 5))
sns.boxplot(data=df, x="deporte", y="duracion_min")
plt.title("Duracion por deporte")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(salida / "duracion_por_deporte.png", dpi=150)
plt.close()
plt.figure(figsize=(7, 6))
sns.heatmap(correlacion, annot=True, cmap="coolwarm", vmin=-1, vmax=1)
plt.title("Correlaciones de Pearson")
plt.tight_layout()
plt.savefig(salida / "correlaciones.png", dpi=150)
plt.close()
df["deporte"] = df["deporte"].fillna("Sin dato")
fig = px.scatter(df, x="duracion_min", y="carga_percibida", color="deporte", title="Carga y duracion")
fig.write_html(salida / "carga_duracion.html")
print("Resultados guardados en", salida)

