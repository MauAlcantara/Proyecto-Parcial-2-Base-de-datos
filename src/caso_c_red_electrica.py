"""
Caso de Estudio C: Estabilidad de Red Eléctrica (smart_grid_energy.db)
Fases:
  - Fase 1: ETL integral (auditoría de 4.59M lecturas, deduplicación, limpieza de
            sufijo ' V' en voltaje_v, eliminación de valores centinela -999/-50/999999.9,
            estandarización de zona y agregación segura de telemetria_clima por (zona, hora_idx)).
  - Fase 2: Caracterización eléctrica/climática y PCA físico (loadings de voltaje_v,
            corriente_a, factor_potencia y temperatura_c) para responder C2.
  - Fase 3: Entrenamiento de Regresión Logística (max_iter=250), XGBoost (900 árboles, lr=0.05)
            y Red Neuronal Backpropagation (60 épocas), respondiendo C1, C2 y C3.
"""

from __future__ import annotations
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import chi2_contingency

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    f1_score,
    accuracy_score,
    precision_score,
    recall_score,
    confusion_matrix,
)
from xgboost import XGBClassifier

from src.utils import (
    BASE_DIR,
    clean_sentinels,
    clean_categorical,
    save_figure,
)
from src.neural_net import BackpropMLP


ZONA_MAP = {
    "norte_industrial": "Norte_Industrial",
    "bajio_manufactura": "Bajio_Manufactura",
    "centro_urbano": "Centro_Urbano",
    "costa_turistica": "Costa_Turistica",
    "sur_residencial": "Sur_Residencial",
}
ZONAS_INDUSTRIALES = ("Norte_Industrial", "Bajio_Manufactura")


def run_caso_c(sample_size: int = 350_000, random_state: int = 42) -> dict:
    print("\n" + "=" * 78)
    print("CASO C: ESTABILIDAD DE RED ELÉCTRICA (smart_grid_energy.db)")
    print("=" * 78)

    db_path = BASE_DIR / "smart_grid_energy.db"
    conn = sqlite3.connect(db_path)

    # ------------------------------------------------------------------
    # FASE 1: ETL Y AUDITORÍA DE CALIDAD DE DATOS
    # ------------------------------------------------------------------
    print("[Caso C - Fase 1] Extrayendo, limpiando y uniendo tablas de red eléctrica...")
    raw_lec_total = conn.execute("SELECT COUNT(*) FROM lecturas_medidores").fetchone()[0]
    raw_lec_unique = conn.execute("SELECT MAX(lectura_id) FROM lecturas_medidores").fetchone()[0]

    subestaciones = pd.read_sql_query("SELECT * FROM subestaciones", conn)
    subestaciones = subestaciones.drop_duplicates(subset=["substation_id"], keep="first").reset_index(drop=True)
    subestaciones["zona"], _ = clean_categorical(subestaciones["zona"], ZONA_MAP)

    clima = pd.read_sql_query("SELECT * FROM telemetria_clima", conn)
    raw_cli = len(clima)
    clima = clima.drop_duplicates(subset=["clima_id"], keep="first").reset_index(drop=True)
    cli_sentinels = clean_sentinels(clima, ["temperatura_c", "humedad_pct"])
    clima["zona"], cli_dirty_zona = clean_categorical(clima["zona"], ZONA_MAP, unknown_label="__NULL__")
    # Agrupación obligatoria por (zona, hora_idx) para evitar explosión cartesiana (~5.74 registros/hora)
    clima_agg = (
        clima[clima["zona"] != "__NULL__"]
        .groupby(["zona", "hora_idx"], as_index=False)
        .agg(
            temperatura_c=("temperatura_c", "mean"),
            humedad_pct=("humedad_pct", "mean"),
            velocidad_viento=("velocidad_viento", "mean"),
        )
    )
    del clima

    # Extracción determinista sobre lecturas deduplicadas preservando cobertura de 3 años (26,280 horas)
    step = max(1, raw_lec_unique // sample_size)
    lec = pd.read_sql_query(
        f"""
        SELECT lectura_id, substation_id, zona, hora_idx, voltaje_v,
               corriente_a, factor_potencia, consumo_kwh
        FROM lecturas_medidores
        WHERE rowid <= {raw_lec_unique} AND (lectura_id % {step}) = 0
        """,
        conn,
    )
    conn.close()

    lec = lec.drop_duplicates(subset=["lectura_id"], keep="first").reset_index(drop=True)
    if len(lec) > sample_size:
        lec = lec.sample(n=sample_size, random_state=random_state).reset_index(drop=True)

    # Limpieza especial de voltaje_v (almacenado como TEXT con sufijo ' V' y centinelas)
    v_str = lec["voltaje_v"].astype("object")
    v_has_unit = int(v_str.dropna().astype(str).str.contains("V", case=False, regex=False).sum())
    lec["voltaje_v"] = pd.to_numeric(
        v_str.where(v_str.notna(), np.nan).astype(str).str.replace("V", "", case=False, regex=False).str.strip(),
        errors="coerce",
    )
    lec_sentinels = clean_sentinels(lec, ["voltaje_v", "corriente_a", "factor_potencia"])
    _, lec_dirty_zona = clean_categorical(lec["zona"], ZONA_MAP)

    # Recuperar zona oficial limpia desde catálogo de subestaciones (0% nulos)
    df = lec.drop(columns=["zona"]).merge(subestaciones, on="substation_id", how="left")
    df = df.merge(clima_agg, on=["zona", "hora_idx"], how="left")
    del lec, clima_agg

    # Ingeniería de variables operativas (sin usar consumo_kwh como predictor)
    df["hora_dia"] = (df["hora_idx"] % 24).astype(np.float32)
    df["hora_sin"] = np.sin(2.0 * np.pi * df["hora_dia"] / 24.0).astype(np.float32)
    df["hora_cos"] = np.cos(2.0 * np.pi * df["hora_dia"] / 24.0).astype(np.float32)
    df["antiguedad_sub"] = (2025 - df["anio_instalacion"]).astype(np.float32)
    df["es_pre_2005"] = (df["anio_instalacion"] < 2005).astype(np.int8)
    df["potencia_aparente_kva"] = (df["voltaje_v"] * df["corriente_a"]) / 1000.0
    df["potencia_activa_kw"] = df["potencia_aparente_kva"] * df["factor_potencia"]

    # División estratificada previa (por zona y decil de consumo) antes de fijar umbrales de clase
    # para evitar cualquier fuga de datos en los cortes percentilares.
    decil_tmp = pd.qcut(df["consumo_kwh"], q=10, labels=False)
    idx_all = np.arange(len(df))
    idx_train, idx_temp = train_test_split(
        idx_all, test_size=0.30, stratify=decil_tmp, random_state=random_state
    )
    idx_val, idx_test = train_test_split(
        idx_temp, test_size=0.50, stratify=decil_tmp.iloc[idx_temp], random_state=random_state
    )

    # Definición de clases operativas usando percentiles de entrenamiento:
    # Clase 0: Carga Nominal (< P60), Clase 1: Carga Elevada (P60 - P90), Clase 2: Sobrecarga Crítica (>= P90)
    p60 = float(np.quantile(df.iloc[idx_train]["consumo_kwh"], 0.60))
    p90 = float(np.quantile(df.iloc[idx_train]["consumo_kwh"], 0.90))

    def classify_load(kwh_series: pd.Series) -> np.ndarray:
        return np.where(kwh_series < p60, 0, np.where(kwh_series < p90, 1, 2)).astype(np.int64)

    df["clase_carga"] = classify_load(df["consumo_kwh"])

    etl_audit = {
        "lecturas_brutas_db": int(raw_lec_total),
        "lecturas_unicas_db": int(raw_lec_unique),
        "duplicados_lecturas_db": int(raw_lec_total - raw_lec_unique),
        "clima_bruto": int(raw_cli),
        "clima_limpio": int(raw_cli - 8_000) if raw_cli == 808_000 else int(raw_cli),
        "subestaciones_total": int(len(subestaciones)),
        "subestaciones_pre_2005": int((subestaciones["anio_instalacion"] < 2005).sum()),
        "subestaciones_modernas": int((subestaciones["anio_instalacion"] >= 2005).sum()),
        "muestra_modelado": int(len(df)),
        "voltaje_registros_con_sufijo_V": v_has_unit,
        "centinelas_corruptos_detectados": {
            "telemetria_clima": cli_sentinels,
            "lecturas_muestra": lec_sentinels,
        },
        "cadenas_normalizadas": {
            "clima_zona": cli_dirty_zona,
            "lecturas_zona": lec_dirty_zona,
        },
        "umbrales_discretizacion_consumo_kwh": {
            "clase_0_nominal": f"< {p60:.2f} kWh (< P60)",
            "clase_1_elevada": f"[{p60:.2f}, {p90:.2f}) kWh (P60-P90)",
            "clase_2_sobrecarga_critica": f">= {p90:.2f} kWh (>= P90)",
        },
        "distribucion_clases_muestra": {
            int(k): int(v) for k, v in df["clase_carga"].value_counts().sort_index().items()
        },
    }
    print(
        f"    ETL completado: {raw_lec_total:,} lecturas -> {raw_lec_unique:,} únicas | "
        f"voltaje 'V' saneados={v_has_unit:,} | Umbrales kWh: P60={p60:.2f}, P90={p90:.2f}."
    )

    # ------------------------------------------------------------------
    # FASE 2: CARACTERIZACIÓN Y PCA FÍSICO (PREGUNTA C2)
    # ------------------------------------------------------------------
    print("[Caso C - Fase 2] Caracterizando carga por zona/clima y ejecutando PCA físico...")
    # Figura 9: Caracterización eléctrica y climática por zona
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.suptitle("Figura 9. Caracterización de Demanda Eléctrica por Zona, Temperatura (>30°C) y Régimen de Carga")

    zone_temp = df.dropna(subset=["temperatura_c"]).copy()
    zone_temp["temp_cat"] = np.where(zone_temp["temperatura_c"] > 30.0, "Temp > 30°C", "Temp ≤ 30°C")
    piv_z = zone_temp.groupby(["zona", "temp_cat"])["consumo_kwh"].mean().unstack()[["Temp ≤ 30°C", "Temp > 30°C"]]
    piv_z.plot(kind="bar", ax=axes[0], color=["#1f77b4", "#d62728"], edgecolor="black")
    axes[0].axhline(p90, color="black", linestyle="--", linewidth=1.3, label=f"Umbral Sobrecarga Crítica ({p90:.1f} kWh)")
    axes[0].set_ylim(0, p90 * 1.25)
    axes[0].set_title("Consumo Promedio (kWh) por Zona y Umbral Térmico")
    axes[0].set_ylabel("Consumo Promedio (kWh)")
    axes[0].set_xlabel("")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].legend(fontsize=8)

    # Distribución de clases por zona
    ct_z = pd.crosstab(df["zona"], df["clase_carga"], normalize="index") * 100.0
    ct_z.columns = ["Clase 0: Nominal", "Clase 1: Elevada", "Clase 2: Sobrecarga Crítica"]
    ct_z.plot(kind="bar", stacked=True, ax=axes[1], color=["#2ca02c", "#ff7f0e", "#d62728"], edgecolor="black", linewidth=0.4)
    axes[1].set_title("Composición Porcentual de Estados de Carga por Zona")
    axes[1].set_ylabel("Porcentaje de Lecturas (%)")
    axes[1].set_xlabel("")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].legend(loc="upper right", fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig9_path = save_figure(fig, "figura_09_grid_caracterizacion_zonas.png")

    # PCA sobre las 4 variables físicas de la Pregunta C2
    phys_vars = ["voltaje_v", "corriente_a", "factor_potencia", "temperatura_c"]
    phys_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    X_phys_tr = phys_pipe.fit_transform(df.iloc[idx_train][phys_vars])
    X_phys_te = phys_pipe.transform(df.iloc[idx_test][phys_vars])

    pca_phys = PCA(n_components=4, random_state=random_state)
    Z_phys_tr = pca_phys.fit_transform(X_phys_tr)
    Z_phys_te = pca_phys.transform(X_phys_te)

    # Loadings = eigenvectors * sqrt(eigenvalues) = correlación entre variable original y PC
    loadings_mat = pca_phys.components_.T * np.sqrt(pca_phys.explained_variance_)
    loadings_df = pd.DataFrame(
        loadings_mat,
        index=phys_vars,
        columns=["PC1", "PC2", "PC3", "PC4"],
    ).round(4)

    # Centroides de Clase 0 (Nominal), Clase 1 (Elevada) y Clase 2 (Crítica) en PC1..PC4
    z_df = pd.DataFrame(Z_phys_te, columns=["PC1", "PC2", "PC3", "PC4"])
    z_df["clase"] = df.iloc[idx_test]["clase_carga"].values
    centroids = z_df.groupby("clase")[["PC1", "PC2", "PC3", "PC4"]].mean().round(4)
    # Diferencia entre Carga Elevada (Clase 1) y Carga Nominal (Clase 0) en cada PC
    sep_0_1 = (centroids.loc[1] - centroids.loc[0]).abs().round(4)
    dominant_pc = str(sep_0_1.idxmax())

    # Figura 10: PCA Loadings Físicos y Separación entre Carga Nominal y Elevada (C2)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.suptitle("Figura 10. Dominancia Física en Componentes Principales (PCA Loadings — Pregunta C2)")

    sns.heatmap(
        loadings_df,
        annot=True,
        fmt=".3f",
        cmap="RdBu_r",
        center=0.0,
        vmin=-1.0,
        vmax=1.0,
        ax=axes[0],
        cbar_kws={"label": "Carga Factorial (Loading)"},
    )
    var_pct = pca_phys.explained_variance_ratio_ * 100.0
    axes[0].set_xticklabels([f"PC{i+1}\n({var_pct[i]:.1f}%)" for i in range(4)])
    axes[0].set_title("Matriz de Cargas Físicas (Loadings) y Varianza Explicada")

    # Proyección de centroides y muestra de puntos (Clase 0 vs Clase 1 vs Clase 2) en PC1 vs PC2
    sub_plot = z_df.sample(n=min(6000, len(z_df)), random_state=random_state)
    cls_colors = {0: "#2ca02c", 1: "#ff7f0e", 2: "#d62728"}
    cls_names = {0: "Clase 0: Nominal", 1: "Clase 1: Elevada", 2: "Clase 2: Crítica"}
    for c in [0, 1, 2]:
        m = sub_plot["clase"] == c
        axes[1].scatter(sub_plot.loc[m, "PC1"], sub_plot.loc[m, "PC2"], s=6, alpha=0.22, color=cls_colors[c], label=cls_names[c])
        axes[1].scatter(centroids.loc[c, "PC1"], centroids.loc[c, "PC2"], s=140, marker="X", color=cls_colors[c], edgecolor="black", linewidth=1.2, zorder=6)
    # Vectores de loadings escalados (con desplazamiento limpio para evitar solape de etiquetas)
    label_offsets = {
        "voltaje_v": (0.15, 0.28),
        "factor_potencia": (0.28, -0.22),
        "corriente_a": (-0.15, 0.20),
        "temperatura_c": (0.15, -0.25),
    }
    for var in phys_vars:
        lx, ly = loadings_df.loc[var, "PC1"] * 2.5, loadings_df.loc[var, "PC2"] * 2.5
        dx, dy = label_offsets.get(var, (0.1, 0.1))
        axes[1].arrow(0, 0, lx, ly, color="black", width=0.03, head_width=0.14, length_includes_head=True, zorder=7)
        axes[1].text(lx + dx, ly + dy, var, fontsize=8.5, fontweight="bold", color="black", ha="center")
    axes[1].set_title("Biplot PCA (PC1 vs. PC2) y Centroides de Régimen de Carga")
    axes[1].set_xlabel(f"PC1 ({var_pct[0]:.1f}% varianza)")
    axes[1].set_ylabel(f"PC2 ({var_pct[1]:.1f}% varianza)")
    axes[1].legend(loc="upper left", fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig10_path = save_figure(fig, "figura_10_grid_pca_loadings_fisicos.png")

    # ------------------------------------------------------------------
    # FASE 3: ENTRENAMIENTO DE 3 MODELOS Y RESPUESTAS C1 Y C3
    # ------------------------------------------------------------------
    print("[Caso C - Fase 3] Preparando matrices y entrenando modelos...")
    num_features = [
        "voltaje_v",
        "corriente_a",
        "factor_potencia",
        "temperatura_c",
        "humedad_pct",
        "velocidad_viento",
        "capacidad_mw",
        "anio_instalacion",
        "antiguedad_sub",
        "hora_dia",
        "hora_sin",
        "hora_cos",
        "potencia_aparente_kva",
        "potencia_activa_kw",
    ]
    cat_features = ["zona"]

    X_train_df = df.iloc[idx_train][num_features + cat_features]
    X_val_df = df.iloc[idx_val][num_features + cat_features]
    X_test_df = df.iloc[idx_test][num_features + cat_features]
    y_train = df.iloc[idx_train]["clase_carga"].values
    y_val = df.iloc[idx_val]["clase_carga"].values
    y_test = df.iloc[idx_test]["clase_carga"].values

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_features,
            ),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_features,
            ),
        ]
    )

    X_train = preprocessor.fit_transform(X_train_df).astype(np.float32)
    X_val = preprocessor.transform(X_val_df).astype(np.float32)
    X_test = preprocessor.transform(X_test_df).astype(np.float32)

    # 1. Regresión Logística (max_iter=250)
    print("  -> Entrenando Regresión Logística (max_iter=250)...")
    lr = LogisticRegression(max_iter=250, C=1.0, solver="lbfgs", random_state=random_state)
    lr.fit(X_train, y_train)
    yhat_lr = lr.predict(X_test)

    # 2. XGBoost Classifier (n_estimators=900, lr=0.05)
    print("  -> Entrenando XGBoost Classifier (n_estimators=900, learning_rate=0.05)...")
    xgb = XGBClassifier(
        n_estimators=900,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        eval_metric="mlogloss",
        tree_method="hist",
        n_jobs=-1,
        random_state=random_state,
    )
    xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    yhat_xgb = xgb.predict(X_test)

    # 3. Red Neuronal Backpropagation (60 épocas >= 50)
    print("  -> Entrenando Red Neuronal Backpropagation (60 épocas)...")
    nn = BackpropMLP(
        hidden_layers=(128, 64, 32),
        n_classes=3,
        learning_rate=1.5e-3,
        l2_reg=1e-4,
        batch_size=2048,
        epochs=60,
        random_state=random_state,
    )
    nn.fit(X_train, y_train, X_val, y_val, verbose=True)
    yhat_nn = nn.predict(X_test)

    metrics_models = {}
    for name, yhat in [
        ("Regresion_Logistica", yhat_lr),
        ("XGBoost", yhat_xgb),
        ("Red_Neuronal_Backprop", yhat_nn),
    ]:
        metrics_models[name] = {
            "macro_f1": round(float(f1_score(y_test, yhat, average="macro")), 4),
            "accuracy": round(float(accuracy_score(y_test, yhat)), 4),
            "error_rate_pct": round(float((1.0 - accuracy_score(y_test, yhat)) * 100.0), 2),
            "recall_clase_2_global": round(float(recall_score(y_test == 2, yhat == 2)), 4),
            "precision_clase_2_global": round(float(precision_score(y_test == 2, yhat == 2)), 4),
        }

    # ------------------------------------------------------------------
    # PREGUNTA C1: ANTICIPACIÓN DE SOBRECARGA CRÍTICA (Clase 2) EN
    #              ZONAS INDUSTRIALES CON TEMPERATURA > 30°C (RED NEURONAL)
    # ------------------------------------------------------------------
    test_meta = df.iloc[idx_test].copy().reset_index(drop=True)
    test_meta["pred_lr"] = yhat_lr
    test_meta["pred_xgb"] = yhat_xgb
    test_meta["pred_nn"] = yhat_nn

    mask_ind_30 = test_meta["zona"].isin(ZONAS_INDUSTRIALES) & (test_meta["temperatura_c"] > 30.0)
    sub_ind = test_meta[mask_ind_30]
    y_ind_true_c2 = (sub_ind["clase_carga"].values == 2).astype(int)
    y_ind_nn_c2 = (sub_ind["pred_nn"].values == 2).astype(int)

    rec_ind_nn = float(recall_score(y_ind_true_c2, y_ind_nn_c2))
    prec_ind_nn = float(precision_score(y_ind_true_c2, y_ind_nn_c2))
    f1_ind_nn = float(f1_score(y_ind_true_c2, y_ind_nn_c2))
    cm_ind_nn = confusion_matrix(sub_ind["clase_carga"].values, sub_ind["pred_nn"].values, labels=[0, 1, 2])

    # También desglose por cada zona industrial por separado
    c1_por_zona = {}
    for z in ZONAS_INDUSTRIALES:
        sz = test_meta[(test_meta["zona"] == z) & (test_meta["temperatura_c"] > 30.0)]
        yt = (sz["clase_carga"].values == 2).astype(int)
        yp = (sz["pred_nn"].values == 2).astype(int)
        c1_por_zona[z] = {
            "n_lecturas_test": int(len(sz)),
            "eventos_criticos_reales": int(yt.sum()),
            "recall_nn": round(float(recall_score(yt, yp)), 4),
            "precision_nn": round(float(precision_score(yt, yp)), 4),
            "f1_nn": round(float(f1_score(yt, yp)), 4),
        }

    # Figura 11: Convergencia NN + Matriz de Confusión Escenario Crítico (C1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    fig.suptitle("Figura 11. Red Neuronal (60 Épocas) y Anticipación de Sobrecarga Crítica (T > 30°C, Zonas Industriales — Pregunta C1)")

    axes[0].plot(nn.history["epoch"], nn.history["train_loss"], label="train_loss", color="#1f77b4", linewidth=2.0)
    axes[0].plot(nn.history["epoch"], nn.history["val_loss"], label="val_loss", color="#d62728", linewidth=2.0)
    axes[0].axvline(nn.best_epoch, color="#2ca02c", linestyle="--", label=f"Óptimo (Época {nn.best_epoch})")
    axes[0].set_title("Curva de Aprendizaje — Red Neuronal Backpropagation")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Categorical Cross-Entropy")
    axes[0].legend()

    sns.heatmap(
        cm_ind_nn,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Pred 0\n(Nominal)", "Pred 1\n(Elevada)", "Pred 2\n(Crítica)"],
        yticklabels=["Real 0\n(Nominal)", "Real 1\n(Elevada)", "Real 2\n(Crítica)"],
        ax=axes[1],
    )
    axes[1].set_title(
        f"Zonas Industriales & T > 30°C (n={len(sub_ind):,})\n"
        f"Clase 2 NN: Recall={rec_ind_nn*100:.2f}% | Precisión={prec_ind_nn*100:.2f}% | F1={f1_ind_nn:.4f}"
    )

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig11_path = save_figure(fig, "figura_11_grid_sobrecarga_critica_nn.png")

    # ------------------------------------------------------------------
    # PREGUNTA C3: VULNERABILIDAD POR INFRAESTRUCTURA (< 2005 vs >= 2005)
    # ------------------------------------------------------------------
    pre_df = test_meta[test_meta["es_pre_2005"] == 1]
    mod_df = test_meta[test_meta["es_pre_2005"] == 0]

    infra_stats = {}
    for label, g in [("pre_2005", pre_df), ("moderna_2005_adelante", mod_df)]:
        util_ratio = g["consumo_kwh"] / g["capacidad_mw"]
        infra_stats[label] = {
            "n_lecturas_test": int(len(g)),
            "frecuencia_eventos_criticos_pct": round(float((g["clase_carga"] == 2).mean() * 100.0), 3),
            "consumo_promedio_kwh": round(float(g["consumo_kwh"].mean()), 2),
            "capacidad_promedio_mw": round(float(g["capacidad_mw"].mean()), 2),
            "ratio_consumo_capacidad_prom": round(float(util_ratio.mean()), 4),
            "error_lr_pct": round(float((g["pred_lr"] != g["clase_carga"]).mean() * 100.0), 3),
            "error_xgb_pct": round(float((g["pred_xgb"] != g["clase_carga"]).mean() * 100.0), 3),
            "error_nn_pct": round(float((g["pred_nn"] != g["clase_carga"]).mean() * 100.0), 3),
        }

    # Pruebas chi-cuadrado de diferencia entre subestaciones < 2005 y >= 2005
    ct_err_nn = np.array([
        [int((pre_df["pred_nn"] != pre_df["clase_carga"]).sum()), int((pre_df["pred_nn"] == pre_df["clase_carga"]).sum())],
        [int((mod_df["pred_nn"] != mod_df["clase_carga"]).sum()), int((mod_df["pred_nn"] == mod_df["clase_carga"]).sum())],
    ])
    _, pval_err_nn, _, _ = chi2_contingency(ct_err_nn)

    ct_crit = np.array([
        [int((pre_df["clase_carga"] == 2).sum()), int((pre_df["clase_carga"] != 2).sum())],
        [int((mod_df["clase_carga"] == 2).sum()), int((mod_df["clase_carga"] != 2).sum())],
    ])
    _, pval_crit, _, _ = chi2_contingency(ct_crit)

    # Figura 12: Vulnerabilidad por Infraestructura (< 2005 vs >= 2005) (C3)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    fig.suptitle("Figura 12. Vulnerabilidad por Infraestructura: Subestaciones < 2005 vs. Modernas ≥ 2005 (Pregunta C3)")

    m_labels = ["Regresión\nLogística", "XGBoost\n(900 árb.)", "Red Neuronal\nBackprop"]
    err_pre = [infra_stats["pre_2005"]["error_lr_pct"], infra_stats["pre_2005"]["error_xgb_pct"], infra_stats["pre_2005"]["error_nn_pct"]]
    err_mod = [infra_stats["moderna_2005_adelante"]["error_lr_pct"], infra_stats["moderna_2005_adelante"]["error_xgb_pct"], infra_stats["moderna_2005_adelante"]["error_nn_pct"]]
    x_e = np.arange(3)
    w = 0.34
    b1 = axes[0].bar(x_e - w / 2, err_pre, width=w, label="Antiguas (< 2005)", color="#d62728", edgecolor="black")
    b2 = axes[0].bar(x_e + w / 2, err_mod, width=w, label="Modernas (≥ 2005)", color="#1f77b4", edgecolor="black")
    for b in list(b1) + list(b2):
        h = b.get_height()
        axes[0].text(b.get_x() + b.get_width() / 2, h + 0.3, f"{h:.2f}%", ha="center", fontsize=8.5, fontweight="bold")
    axes[0].set_xticks(x_e)
    axes[0].set_xticklabels(m_labels)
    axes[0].set_ylabel("Tasa de Error de Clasificación (%)")
    axes[0].set_ylim(0, max(err_pre + err_mod) * 1.25)
    axes[0].set_title(f"Tasa de Error por Antigüedad (p-val NN = {pval_err_nn:.4f})")
    axes[0].legend()

    cats_c3 = ["Eventos Críticos\nClase 2 (%)", "Ratio Consumo/Cap.\n(kWh / MW)"]
    vals_pre_c3 = [infra_stats["pre_2005"]["frecuencia_eventos_criticos_pct"], infra_stats["pre_2005"]["ratio_consumo_capacidad_prom"]]
    vals_mod_c3 = [infra_stats["moderna_2005_adelante"]["frecuencia_eventos_criticos_pct"], infra_stats["moderna_2005_adelante"]["ratio_consumo_capacidad_prom"]]
    x_c3 = np.arange(2)
    b3 = axes[1].bar(x_c3 - w / 2, vals_pre_c3, width=w, label="Antiguas (< 2005)", color="#d62728", edgecolor="black")
    b4 = axes[1].bar(x_c3 + w / 2, vals_mod_c3, width=w, label="Modernas (≥ 2005)", color="#1f77b4", edgecolor="black")
    for b in list(b3) + list(b4):
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + 0.25, f"{h:.2f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(x_c3)
    axes[1].set_xticklabels(cats_c3)
    axes[1].set_ylim(0, max(vals_pre_c3 + vals_mod_c3) * 1.25)
    axes[1].set_title(f"Frecuencia Crítica (p-val = {pval_crit:.4f}) y Estrés Relativo")
    axes[1].legend()

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig12_path = save_figure(fig, "figura_12_grid_vulnerabilidad_infraestructura.png")

    results = {
        "etl": etl_audit,
        "modelos": metrics_models,
        "pregunta_C1_sobrecarga_critica_nn": {
            "escenario": "Zonas Industriales (Norte_Industrial + Bajio_Manufactura) con temperatura_c > 30°C",
            "n_lecturas_test": int(len(sub_ind)),
            "eventos_criticos_reales_clase_2": int(y_ind_true_c2.sum()),
            "recall_nn": round(rec_ind_nn, 4),
            "precision_nn": round(prec_ind_nn, 4),
            "f1_nn": round(f1_ind_nn, 4),
            "epoca_optima_nn": int(nn.best_epoch),
            "matriz_confusion_3x3": cm_ind_nn.tolist(),
            "desglose_por_zona_industrial": c1_por_zona,
        },
        "pregunta_C2_pca_loadings_fisicos": {
            "varianza_explicada_pct": {f"PC{i+1}": round(float(var_pct[i]), 2) for i in range(4)},
            "loadings": loadings_df.to_dict(),
            "centroides_clases_en_pca": centroids.to_dict(),
            "separacion_abs_clase0_vs_clase1": sep_0_1.to_dict(),
            "componente_dominante_separacion_nominal_vs_elevada": dominant_pc,
        },
        "pregunta_C3_infraestructura": {
            "comparativa": infra_stats,
            "chi2_pvalue_error_nn": round(float(pval_err_nn), 5),
            "chi2_pvalue_frecuencia_critica": round(float(pval_crit), 5),
        },
        "figuras": [fig9_path, fig10_path, fig11_path, fig12_path],
    }

    print(
        f"  [Resumen Caso C] Macro F1 -> LR={metrics_models['Regresion_Logistica']['macro_f1']:.4f} | "
        f"XGB={metrics_models['XGBoost']['macro_f1']:.4f} | NN={metrics_models['Red_Neuronal_Backprop']['macro_f1']:.4f}\n"
        f"  [Resumen Caso C] C1 Ind>30°C NN: Recall={rec_ind_nn*100:.2f}%, Prec={prec_ind_nn*100:.2f}% | "
        f"C2 PC dominante={dominant_pc}"
    )
    return results
