import os, re, json
import numpy as np
import pandas as pd
from datetime import datetime
from scipy.stats import chi2_contingency
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, confusion_matrix

# Rutas de entrada
DOCS_PATH = r"./Ejercicio ANP - Documentos.csv"
EMPS_PATH = r"./Ejercicio ANP - Empleados.csv"

# Carpeta de salida
OUT_DIR = os.path.join(os.getcwd(), "ANP_outputs")
os.makedirs(OUT_DIR, exist_ok=True)

# CONFIGURACIÓN
# Tamaño de muestra para no agotar RAM, mi pc no resistió :(
NROWS = 50_000
print(f"[CFG] NROWS={NROWS}")

# LECTURA )optimizada

print("[IO] Leyendo CSV con optimizaciones de memoria...")
head = pd.read_csv(DOCS_PATH, sep=';', encoding='utf-8', nrows=5)
cols = head.columns.tolist()
dtype_docs = {}
if 'DocumentoId' in cols: dtype_docs['DocumentoId'] = 'Int64'
if 'EmpleadoId'  in cols: dtype_docs['EmpleadoId']  = 'Int64'
if 'Codigo1'     in cols: dtype_docs['Codigo1']     = 'string'
if 'Fecha'       in cols: dtype_docs['Fecha']       = 'string'
if 'Hora'        in cols: dtype_docs['Hora']        = 'string'
if 'Control'     in cols: dtype_docs['Control']     = 'Int8'
if 'Sexo'        in cols: dtype_docs['Sexo']        = 'category'

docs = pd.read_csv(
    DOCS_PATH, sep=';', encoding='utf-8', nrows=NROWS,
    dtype=dtype_docs, low_memory=True, memory_map=True
)
emps = pd.read_csv(EMPS_PATH, sep=';', encoding='utf-8', low_memory=True)
print(f"[IO] Docs shape: {docs.shape} | Emps shape: {emps.shape}")

# 1) TIPOS Y CONVERSIÓN
print("[EDA] Tipos y conversión...")
before_dtypes = docs.dtypes.astype(str).to_dict()
if 'Fecha' in docs.columns:
    docs['Fecha'] = pd.to_datetime(docs['Fecha'], errors='coerce', dayfirst=True)
if 'Hora' in docs.columns:
    docs['Hora'] = docs['Hora'].astype(str).str.strip()
if 'Control' in docs.columns:
    docs['Control'] = pd.to_numeric(docs['Control'], errors='coerce').fillna(0).astype(int)
after_dtypes = docs.dtypes.astype(str).to_dict()
eda_tipos = {"before": before_dtypes, "after": after_dtypes}
with open(os.path.join(OUT_DIR, "eda_tipos.json"), "w", encoding="utf-8") as f:
    json.dump(eda_tipos, f, ensure_ascii=False, indent=2, default=str)
print("[EDA] Tipos listo")

#2) COMPLETITUD 
print("[EDA] Completitud...")
na_counts = docs.isna().sum().to_dict()
na_pct = (docs.isna().mean() * 100).round(3).to_dict()
eda_completitud = {"na_counts": na_counts, "na_pct": na_pct}
with open(os.path.join(OUT_DIR, "eda_completitud.json"), "w", encoding="utf-8") as f:
    json.dump(eda_completitud, f, ensure_ascii=False, indent=2, default=str)
print("[EDA] Completitud listo")

# 3) UNICIDAD
print("[EDA] Unicidad...")
dup_docid = int(docs['DocumentoId'].duplicated().sum()) if 'DocumentoId' in docs.columns else None
subset_cols = [c for c in ['EmpleadoId', 'Codigo1', 'Fecha', 'Hora'] if c in docs.columns]
dup_comp = int(docs.duplicated(subset=subset_cols).sum()) if subset_cols else None
dup_c1_flag = docs['Codigo1'].duplicated(keep=False) if 'Codigo1' in docs.columns else pd.Series([False]*len(docs))
dup_c1_count = int(dup_c1_flag.sum()) if len(dup_c1_flag) > 0 else 0
anom_rate = (dup_c1_count / len(docs)) if len(docs) > 0 else 0.0
eda_unicidad = {
    "dup_DocumentoId": dup_docid,
    "dup_compuesta_cols": subset_cols,
    "dup_compuesta_count": dup_comp,
    "Codigo1_violaciones_unicidad": dup_c1_count,
    "Codigo1_anomalia_%": round(anom_rate*100, 3),
    "Codigo1_anomalia_mayor_90%": bool(anom_rate >= 0.9),
}
with open(os.path.join(OUT_DIR, "eda_unicidad.json"), "w", encoding="utf-8") as f:
    json.dump(eda_unicidad, f, ensure_ascii=False, indent=2, default=str)
print("[EDA] Unicidad listo")

# 4) VALIDEZ 
print("[EDA] Validez...")
time_pat = re.compile(r'^\d{2}:\d{2}:\d{2}$')
if 'Hora' in docs.columns:
    docs['Hora_format_ok'] = docs['Hora'].apply(lambda s: bool(time_pat.match(s)) if isinstance(s, str) else False)
    def parse_time(h):
        try:
            return datetime.strptime(h, "%H:%M:%S").time()
        except:
            return pd.NaT
    docs['Hora_ok'] = docs['Hora'].apply(parse_time)
    hora_format_invalid = int((~docs['Hora_format_ok']).sum())
    hora_no_parseable   = int(docs['Hora_ok'].isna().sum())
else:
    docs['Hora_ok'] = pd.NaT
    hora_format_invalid = 0
    hora_no_parseable = 0

def turno_from_time(t):
    if pd.isna(t): return np.nan
    h = t.hour
    if 6 <= h <= 13: return "Mañana"
    if 14 <= h <= 21: return "Tarde"
    return "Noche"

docs['Turno'] = docs['Hora_ok'].apply(turno_from_time) if 'Hora_ok' in docs.columns else np.nan
valid_sexos = {"M", "F"}
sexo_invalid_count = int((~docs['Sexo'].isin(valid_sexos)).sum()) if 'Sexo' in docs.columns else None
eda_validez = {
    "Hora_formato_invalido": hora_format_invalid,
    "Hora_no_parseable": hora_no_parseable,
    "Sexo_valores_invalidos_count": sexo_invalid_count,
    "Turno_valores_posibles": ["Mañana", "Tarde", "Noche"],
}
with open(os.path.join(OUT_DIR, "eda_validez.json"), "w", encoding="utf-8") as f:
    json.dump(eda_validez, f, ensure_ascii=False, indent=2, default=str)
print("[EDA] Validez listo")

# 5) CONSISTENCIA
print("[EDA] Consistencia...")
emp_missing = []
if 'EmpleadoId' in docs.columns and 'EmpleadoId' in emps.columns:
    emp_missing = sorted(list(set(docs['EmpleadoId'].dropna().astype(str).unique()) - set(emps['EmpleadoId'].dropna().astype(str).unique())))
tasa_error_global = float(docs['Control'].mean()) if 'Control' in docs.columns else None
eda_consistencia = {
    "EmpleadoId_sin_maestro_top": emp_missing[:50],
    "Empleado_12_sin_maestro": ("12" in emp_missing or 12 in emp_missing),
    "Tasa_error_global_Control1": round(tasa_error_global, 6) if tasa_error_global is not None else None,
}
with open(os.path.join(OUT_DIR, "eda_consistencia.json"), "w", encoding="utf-8") as f:
    json.dump(eda_consistencia, f, ensure_ascii=False, indent=2, default=str)
print("[EDA] Consistencia listo")

# KPIs DESEMPEÑO
print("[KPI] Desempeño por operador/turno/sexo...")
if 'EmpleadoId' in docs.columns:
    df = docs.merge(emps, on='EmpleadoId', how='left', suffixes=('', '_emp'))
else:
    df = docs.copy()

def safe_groupby(df, by_cols):
    if not set(by_cols).issubset(df.columns): return pd.DataFrame()
    if 'Control' not in df.columns: return pd.DataFrame()
    out = (df.groupby(by_cols, dropna=False)['Control']
             .agg(N='count', TasaError='mean')
             .reset_index()
             .sort_values('TasaError', ascending=False))
    return out

err_by_op = safe_groupby(df, ['EmpleadoId', 'Empleado'])
err_turno = safe_groupby(df, ['Turno'])
err_sexo  = safe_groupby(df, ['Sexo'])

if not err_by_op.empty: err_by_op.to_csv(os.path.join(OUT_DIR, "desempeno_operador.csv"), index=False)
if not err_turno.empty: err_turno.to_csv(os.path.join(OUT_DIR, "desempeno_turno.csv"), index=False)
if not err_sexo.empty:  err_sexo.to_csv(os.path.join(OUT_DIR, "desempeno_sexo.csv"), index=False)
print("[KPI] Desempeño listo")

# CHI-CUADRADO
print("[STAT] Chi-cuadrado Turno vs Control...")
if {'Turno','Control'}.issubset(docs.columns):
    cont = pd.crosstab(docs['Turno'], docs['Control']).fillna(0).astype(int)
    chi2, pval, dof, exp = chi2_contingency(cont)
    with open(os.path.join(OUT_DIR, "chi2_result.txt"), "w", encoding="utf-8") as f:
        f.write(f"chi2={chi2:.6f}\n")
        f.write(f"gl={dof}\n")
        f.write(f"p-valor={pval:.8f}\n")
    print("[STAT] Chi-cuadrado listo")
else:
    with open(os.path.join(OUT_DIR, "chi2_result.txt"), "w", encoding="utf-8") as f:
        f.write("Insuficientes columnas para chi-cuadrado (requiere Turno y Control)\n")
    print("[STAT] Chi-cuadrado omitido (faltan columnas)")

# MODELOS (LIVIANOS)
print("[ML] Preparando muestra y features livianas...")
dfm = df.copy()
if 'Control' not in dfm.columns or dfm['Control'].nunique() == 0:
    metrics = {"error": "No se encontró la columna Control o no hay clases suficientes"}
    with open(os.path.join(OUT_DIR, "model_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)
    print("[ML] Omitido (no hay Control)")
else:
    # muestra acotada
    n_sample = min(20000, len(dfm))
    if n_sample < len(dfm) and dfm['Control'].nunique()==2:
        dfm = dfm.sample(n=n_sample, random_state=42, stratify=dfm['Control'])
    else:
        dfm = dfm.sample(n=n_sample, random_state=42) if len(dfm)>n_sample else dfm

    # agrupar EmpleadoId a top-100 para bajar cardinalidad
    if 'EmpleadoId' in dfm.columns:
        top_k = 100
        top_ids = dfm['EmpleadoId'].value_counts(dropna=False).index[:top_k]
        dfm['EmpleadoId_grp'] = np.where(dfm['EmpleadoId'].isin(top_ids), dfm['EmpleadoId'].astype(str), 'OTROS')
    else:
        dfm['EmpleadoId_grp'] = 'OTROS'

    # binning de hora
    if 'Hora' in dfm.columns:
        hnum = pd.to_datetime(dfm['Hora'], errors='coerce').dt.hour.fillna(-1).astype(int)
        dfm['Hora_bin'] = pd.cut(hnum, bins=[-2,5,13,21,24], labels=['Madrugada','Mañana','Tarde','Noche'])
    else:
        dfm['Hora_bin'] = 'N/A'

    feat = [c for c in ['Turno','Sexo','EmpleadoId_grp','Hora_bin'] if c in dfm.columns]
    X = pd.get_dummies(dfm[feat], dummy_na=True, drop_first=False)
    y = dfm['Control'].astype(int).fillna(0)

    print("[ML] Train/test split...")
    strat = y if y.nunique()==2 else None
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=strat)

    print("[ML] Árbol (hiperparámetros livianos)...")
    tree = DecisionTreeClassifier(random_state=42, class_weight='balanced', max_depth=8, min_samples_leaf=50)
    tree.fit(X_train, y_train)
    proba_tree = tree.predict_proba(X_test)[:,1]
    pred_tree  = (proba_tree>=0.5).astype(int)
    auc_tree = float(roc_auc_score(y_test, proba_tree)) if y.nunique()==2 else None
    pr_tree, rc_tree, f1_tree, _ = precision_recall_fscore_support(y_test, pred_tree, average='binary', zero_division=0)
    cm_tree = confusion_matrix(y_test, pred_tree).tolist()

    print("[ML] Random Forest (hiperparámetros livianos)...")
    rf = RandomForestClassifier(
        n_estimators=100, max_depth=12, min_samples_leaf=50,
        n_jobs=-1, random_state=42, class_weight='balanced_subsample'
    )
    rf.fit(X_train, y_train)
    proba_rf = rf.predict_proba(X_test)[:,1]
    pred_rf  = (proba_rf>=0.5).astype(int)
    auc_rf = float(roc_auc_score(y_test, proba_rf)) if y.nunique()==2 else None
    pr_rf, rc_rf, f1_rf, _ = precision_recall_fscore_support(y_test, pred_rf, average='binary', zero_division=0)
    cm_rf = confusion_matrix(y_test, pred_rf).tolist()

    metrics = {
        "DecisionTree": {"AUC": auc_tree, "Recall": float(rc_tree), "F1": float(f1_tree), "CM": cm_tree},
        "RandomForest": {"AUC": auc_rf, "Recall": float(rc_rf), "F1": float(f1_rf), "CM": cm_rf},
        "dataset_used_rows": int(len(dfm)),
        "features_used": feat,
    }
    with open(os.path.join(OUT_DIR, "model_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, default=str)
    print("[ML] Modelos listos")

# Esto lo agrego para facilitar la trascipción de mi informe
print("[OUT] Generando resumen_para_informe.txt...")
res = []
res.append("I. OBJETIVO")
res.append("Evaluar la razonabilidad del proceso de indexado, la calidad de datos y el desempeño de operadores.")
res.append("\nII. ALCANCE Y METODOLOGÍA")
res.append("EDA (tipos, completitud, unicidad, validez, consistencia), desempeño, prueba Chi-cuadrado y modelos (árbol y random forest) con hiperparámetros livianos.")
res.append("\nIII. TRABAJO REALIZADO")
res.append(f"- Universo analizado (muestra): {len(docs):,} registros.")
res.append("\nIV. HALLAZGOS PRINCIPALES")
res.append(f"- Duplicados DocumentoId: {dup_docid}")
res.append(f"- Duplicados clave compuesta {subset_cols}: {dup_comp}")
res.append(f"- Codigo1 UNIQUE → violaciones: {eda_unicidad['Codigo1_violaciones_unicidad']} ({eda_unicidad['Codigo1_anomalia_%']}%)")
res.append(f"- EmpleadoId sin maestro (ej. 12): {emp_missing[:10]} (12 presente: {('12' in emp_missing)})")
res.append(f"- Hora formato inválido: {eda_validez['Hora_formato_invalido']} | Hora no parseable: {eda_validez['Hora_no_parseable']}")
if tasa_error_global is not None:
    res.append(f"- Tasa global Control=1: {tasa_error_global:.3%}")
else:
    res.append("- Tasa global Control=1: N/D")
res.append("\nV. MODELOS (ANEXO)")
res.append("Ver model_metrics.json para AUC, Recall, F1 y matriz de confusión de Árbol y Random Forest (hiperparámetros livianos).")
with open(os.path.join(OUT_DIR, "resumen_para_informe.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(res))
print("[OUT] Escritos en ANP_outputs/")
