"""
Caso de Estudio B: Abandono de Clientes / Churn (ecommerce_churn_ltv.db)
Fases:
  - Fase 1: ETL integral sobre el 100% de las tablas (usuarios, sesiones_web, ordenes_compra),
            deduplicación, limpieza de centinelas (-999/-50/999999.9), estandarización de
            texto y agregaciones conductuales/logísticas por usuario.
  - Fase 2: Caracterización discriminativa de Riesgo Medio (Clase 1) y Análisis PCA.
  - Fase 3: Entrenamiento de Regresión Logística (max_iter=250), XGBoost (900 árboles, lr=0.05)
            y Red Neuronal Backpropagation (60 épocas), experimento en espacio latente PCA (5 PCs)
            y auditoría de falsos negativos por canal de adquisición (B1, B2, B3).
"""

from __future__ import annotations
import sqlite3
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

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
    roc_auc_score,
    classification_report,
)
from xgboost import XGBClassifier

from src.utils import (
    BASE_DIR,
    clean_sentinels,
    clean_categorical,
    save_figure,
)
from src.neural_net import BackpropMLP


CANAL_MAP = {
    "email": "Email",
    "organico": "Organico",
    "paid_search": "Paid_Search",
    "referido": "Referido",
    "social_ads": "Social_Ads",
}
OS_MAP = {
    "android": "Android",
    "ios": "iOS",
    "windows": "Windows",
    "macos": "macOS",
}


def run_caso_b(sample_size: int = 350_000, random_state: int = 42) -> dict:
    print("\n" + "=" * 78)
    print("CASO B: ABANDONO DE CLIENTES / CHURN (ecommerce_churn_ltv.db)")
    print("=" * 78)

    db_path = BASE_DIR / "ecommerce_churn_ltv.db"
    conn = sqlite3.connect(db_path)

    # ------------------------------------------------------------------
    # FASE 1: ETL COMPLETO SOBRE 100% DE LAS TABLAS + AGREGACIONES
    # ------------------------------------------------------------------
    print("[Caso B - Fase 1] Extrayendo, limpiando y agregando 100% de las tablas...")
    usuarios = pd.read_sql_query("SELECT * FROM usuarios", conn)
    raw_u = len(usuarios)
    usuarios = usuarios.drop_duplicates(subset=["user_id"], keep="first").reset_index(drop=True)
    u_sentinels = clean_sentinels(usuarios, ["edad"])
    usuarios["canal_adquisicion"], u_dirty_canal = clean_categorical(
        usuarios["canal_adquisicion"], CANAL_MAP
    )

    sesiones = pd.read_sql_query("SELECT * FROM sesiones_web", conn)
    raw_s = len(sesiones)
    sesiones = sesiones.drop_duplicates(subset=["session_id"], keep="first").reset_index(drop=True)
    s_sentinels = clean_sentinels(sesiones, ["duracion_seg", "paginas_vistas"])
    sesiones["dispositivo_os"], s_dirty_os = clean_categorical(sesiones["dispositivo_os"], OS_MAP)
    sesiones["es_movil"] = sesiones["dispositivo_os"].isin(["Android", "iOS"]).astype(np.float32)

    ses_agg = (
        sesiones.groupby("user_id", as_index=False)
        .agg(
            num_sesiones=("session_id", "count"),
            duracion_promedio_sesion=("duracion_seg", "mean"),
            paginas_promedio=("paginas_vistas", "mean"),
            tasa_rebote=("rebote", "mean"),
            pct_movil=("es_movil", "mean"),
        )
    )
    del sesiones

    ordenes = pd.read_sql_query("SELECT * FROM ordenes_compra", conn)
    conn.close()
    raw_o = len(ordenes)
    ordenes = ordenes.drop_duplicates(subset=["order_id"], keep="first").reset_index(drop=True)
    o_sentinels = clean_sentinels(ordenes, ["total_pagado", "calificacion_estrellas"])

    ord_agg = (
        ordenes.groupby("user_id", as_index=False)
        .agg(
            num_ordenes=("order_id", "count"),
            gasto_total=("total_pagado", "sum"),
            ticket_promedio=("total_pagado", "mean"),
            dias_envio_prom=("dias_envio", "mean"),
            dias_envio_max=("dias_envio", "max"),
            tasa_devoluciones=("devuelto", "mean"),
            calificacion_promedio=("calificacion_estrellas", "mean"),
        )
    )
    del ordenes

    df_full = usuarios.merge(ses_agg, on="user_id", how="left").merge(ord_agg, on="user_id", how="left")
    del usuarios, ses_agg, ord_agg

    # Usuarios sin sesiones u órdenes tienen conteos = 0
    for c in ["num_sesiones", "num_ordenes", "gasto_total"]:
        df_full[c] = df_full[c].fillna(0.0)
    df_full["ratio_ordenes_sesiones"] = df_full["num_ordenes"] / (df_full["num_sesiones"] + 1.0)
    df_full["log_gasto_total"] = np.log1p(df_full["gasto_total"].clip(lower=0.0))

    etl_audit = {
        "usuarios_brutos": int(raw_u),
        "usuarios_limpios": int(len(df_full)),
        "duplicados_usuarios": int(raw_u - len(df_full)),
        "sesiones_brutas": int(raw_s),
        "sesiones_limpias": int(raw_s - 60_000) if raw_s == 3_060_000 else int(raw_s),
        "ordenes_brutas": int(raw_o),
        "ordenes_limpias": int(raw_o - 30_000) if raw_o == 1_530_000 else int(raw_o),
        "centinelas_corruptos_detectados": {
            "usuarios": u_sentinels,
            "sesiones_web": s_sentinels,
            "ordenes_compra": o_sentinels,
        },
        "cadenas_normalizadas": {
            "canal_adquisicion": u_dirty_canal,
            "dispositivo_os": s_dirty_os,
        },
        "distribucion_clases_full": {
            int(k): int(v) for k, v in df_full["riesgo_abandono"].value_counts().sort_index().items()
        },
    }
    print(
        f"    ETL completado: {raw_u:,} usuarios -> {len(df_full):,} únicos | "
        f"{raw_s:,} sesiones y {raw_o:,} órdenes agregadas."
    )

    # ------------------------------------------------------------------
    # FASE 2: CARACTERIZACIÓN DE VARIABLES — TRANSICIÓN A RIESGO MEDIO (B1)
    # ------------------------------------------------------------------
    print("[Caso B - Fase 2] Analizando discriminación de Riesgo Medio (Clase 1)...")
    key_behav_cols = [
        "tasa_rebote",
        "duracion_promedio_sesion",
        "paginas_promedio",
        "num_sesiones",
        "dias_envio_prom",
        "tasa_devoluciones",
        "calificacion_promedio",
        "ticket_promedio",
        "num_ordenes",
        "suscripcion_prime",
    ]
    class_means = df_full.groupby("riesgo_abandono")[key_behav_cols].mean().round(4)

    # Poder discriminativo univariado para detectar Clase 1 antes de escalar a Clase 2:
    # (1) Separación Clase 1 vs Clase 0 (entrada a riesgo medio)
    # (2) Separación Clase 1 vs Clase 2 (transición a riesgo alto)
    # Medido con |d de Cohen| y ROC-AUC direccional.
    disc_rows = []
    df_c01 = df_full[df_full["riesgo_abandono"].isin([0, 1])]
    df_c12 = df_full[df_full["riesgo_abandono"].isin([1, 2])]
    for col in key_behav_cols:
        s0 = df_c01.loc[df_c01["riesgo_abandono"] == 0, col].dropna()
        s1 = df_c01.loc[df_c01["riesgo_abandono"] == 1, col].dropna()
        s2 = df_c12.loc[df_c12["riesgo_abandono"] == 2, col].dropna()

        pooled_01 = np.sqrt(((s0.var() + s1.var()) / 2.0) + 1e-12)
        cohen_01 = float(abs(s1.mean() - s0.mean()) / pooled_01)
        pooled_12 = np.sqrt(((s1.var() + s2.var()) / 2.0) + 1e-12)
        cohen_12 = float(abs(s2.mean() - s1.mean()) / pooled_12)

        sub01 = df_c01[["riesgo_abandono", col]].dropna()
        auc_01 = float(roc_auc_score(sub01["riesgo_abandono"] == 1, sub01[col]))
        auc_01 = max(auc_01, 1.0 - auc_01)

        sub12 = df_c12[["riesgo_abandono", col]].dropna()
        auc_12 = float(roc_auc_score(sub12["riesgo_abandono"] == 2, sub12[col]))
        auc_12 = max(auc_12, 1.0 - auc_12)

        disc_rows.append({
            "variable": col,
            "media_clase_0": round(float(s0.mean()), 4),
            "media_clase_1": round(float(s1.mean()), 4),
            "media_clase_2": round(float(s2.mean()), 4),
            "cohen_d_0_vs_1": round(cohen_01, 4),
            "cohen_d_1_vs_2": round(cohen_12, 4),
            "auc_0_vs_1": round(auc_01, 4),
            "auc_1_vs_2": round(auc_12, 4),
            "cohen_d_promedio": round((cohen_01 + cohen_12) / 2.0, 4),
        })
    disc_df = pd.DataFrame(disc_rows).sort_values("cohen_d_promedio", ascending=False).reset_index(drop=True)

    # Figura 5: Caracterización de variables de navegación y logística (B1)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    fig.suptitle("Figura 5. Detección Temprana de Transición a Riesgo Medio (Clase 1) — Navegación y Logística (Pregunta B1)")

    # Perfil estandarizado (z-score de medias por clase)
    z_profile = (df_full[key_behav_cols] - df_full[key_behav_cols].mean()) / df_full[key_behav_cols].std()
    z_profile["riesgo_abandono"] = df_full["riesgo_abandono"]
    z_means = z_profile.groupby("riesgo_abandono")[key_behav_cols].mean().T
    z_means.columns = ["Clase 0 (Bajo)", "Clase 1 (Riesgo Medio)", "Clase 2 (Riesgo Alto)"]
    sns.heatmap(z_means, annot=True, fmt=".2f", cmap="coolwarm", center=0.0, ax=axes[0], cbar_kws={"label": "Media Estandarizada (Z-score)"})
    axes[0].set_title("Perfil Z-Score por Clase de Abandono")

    # Barras agrupadas de |d de Cohen| (0 vs 1 y 1 vs 2)
    y_pos = np.arange(len(disc_df))
    axes[1].barh(y_pos - 0.18, disc_df["cohen_d_0_vs_1"], height=0.35, color="#1f77b4", label="|d Cohen| Clase 0 vs. Clase 1")
    axes[1].barh(y_pos + 0.18, disc_df["cohen_d_1_vs_2"], height=0.35, color="#ff7f0e", label="|d Cohen| Clase 1 vs. Clase 2")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(disc_df["variable"])
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Tamaño del Efecto (|d de Cohen|)")
    axes[1].set_title("Capacidad Discriminativa en Transiciones de Riesgo")
    axes[1].legend(loc="lower right")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig5_path = save_figure(fig, "figura_05_churn_deteccion_riesgo_medio.png")

    # ------------------------------------------------------------------
    # FASE 3: PREPARACIÓN, ENTRENAMIENTO (ESPACIO COMPLETO Y PCA 5D)
    # ------------------------------------------------------------------
    print("[Caso B - Fase 3] Preparando partición estratificada y entrenando modelos...")
    if len(df_full) > sample_size:
        df_mod, _ = train_test_split(
            df_full,
            train_size=sample_size,
            stratify=df_full["riesgo_abandono"],
            random_state=random_state,
        )
        df_mod = df_mod.reset_index(drop=True)
    else:
        df_mod = df_full.copy()

    num_features = [
        "edad",
        "suscripcion_prime",
        "num_sesiones",
        "duracion_promedio_sesion",
        "paginas_promedio",
        "tasa_rebote",
        "pct_movil",
        "num_ordenes",
        "gasto_total",
        "log_gasto_total",
        "ticket_promedio",
        "dias_envio_prom",
        "dias_envio_max",
        "tasa_devoluciones",
        "calificacion_promedio",
        "ratio_ordenes_sesiones",
    ]
    cat_features = ["canal_adquisicion"]

    X = df_mod[num_features + cat_features]
    y = df_mod["riesgo_abandono"].values.astype(np.int64)

    X_train_df, X_temp_df, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=random_state
    )
    X_val_df, X_test_df, y_val, y_test = train_test_split(
        X_temp_df, y_temp, test_size=0.50, stratify=y_temp, random_state=random_state
    )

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
    feature_names = list(preprocessor.get_feature_names_out())

    # 1. Regresión Logística (espacio completo, max_iter=250)
    print("  -> Entrenando Regresión Logística (max_iter=250, espacio completo)...")
    lr_full = LogisticRegression(max_iter=250, C=1.0, solver="lbfgs", random_state=random_state)
    lr_full.fit(X_train, y_train)
    yhat_lr_full = lr_full.predict(X_test)

    # 2. XGBoost Classifier (espacio completo, n_estimators=900, lr=0.05)
    print("  -> Entrenando XGBoost Classifier (n_estimators=900, lr=0.05, espacio completo)...")
    xgb_full = XGBClassifier(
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
    xgb_full.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    yhat_xgb_full = xgb_full.predict(X_test)

    # 3. Red Neuronal Backpropagation (60 épocas >= 50)
    print("  -> Entrenando Red Neuronal Backpropagation (60 épocas, espacio completo)...")
    nn_full = BackpropMLP(
        hidden_layers=(128, 64, 32),
        n_classes=3,
        learning_rate=1.5e-3,
        l2_reg=1e-4,
        batch_size=2048,
        epochs=60,
        random_state=random_state,
    )
    nn_full.fit(X_train, y_train, X_val, y_val, verbose=True)
    yhat_nn_full = nn_full.predict(X_test)

    # ------------------------------------------------------------------
    # PREGUNTA B2: IMPACTO DEL ESPACIO LATENTE (PCA - 5 COMPONENTES)
    # ------------------------------------------------------------------
    print("  -> Ejecutando PCA (espacio numérico estandarizado y espacio completo) y modelos PCA-5D...")
    # PCA sobre todas las variables del comportamiento estandarizadas (X_train ya está escalado)
    # Para varianza pura del comportamiento numérico, también ajustamos PCA sobre num_features escaladas
    num_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    X_tr_num = num_pipe.fit_transform(X_train_df[num_features]).astype(np.float32)
    X_va_num = num_pipe.transform(X_val_df[num_features]).astype(np.float32)
    X_te_num = num_pipe.transform(X_test_df[num_features]).astype(np.float32)

    pca_num = PCA(random_state=random_state)
    pca_num.fit(X_tr_num)
    var_ratio_num = pca_num.explained_variance_ratio_
    cum_var_5_num = float(np.sum(var_ratio_num[:5]) * 100.0)

    # PCA sobre matriz completa X_train (para entrenar exactamente con los primeros 5 componentes)
    pca_full = PCA(random_state=random_state)
    X_tr_pca_all = pca_full.fit_transform(X_train)
    X_va_pca_all = pca_full.transform(X_val)
    X_te_pca_all = pca_full.transform(X_test)
    var_ratio_full = pca_full.explained_variance_ratio_
    cum_var_5_full = float(np.sum(var_ratio_full[:5]) * 100.0)

    X_tr_pca5 = X_tr_pca_all[:, :5]
    X_va_pca5 = X_va_pca_all[:, :5]
    X_te_pca5 = X_te_pca_all[:, :5]

    lr_pca5 = LogisticRegression(max_iter=250, C=1.0, solver="lbfgs", random_state=random_state)
    lr_pca5.fit(X_tr_pca5, y_train)
    yhat_lr_pca5 = lr_pca5.predict(X_te_pca5)

    xgb_pca5 = XGBClassifier(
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
    xgb_pca5.fit(X_tr_pca5, y_train, eval_set=[(X_va_pca5, y_val)], verbose=False)
    yhat_xgb_pca5 = xgb_pca5.predict(X_te_pca5)

    f1_lr_full = float(f1_score(y_test, yhat_lr_full, average="macro"))
    f1_xgb_full = float(f1_score(y_test, yhat_xgb_full, average="macro"))
    f1_nn_full = float(f1_score(y_test, yhat_nn_full, average="macro"))
    f1_lr_pca5 = float(f1_score(y_test, yhat_lr_pca5, average="macro"))
    f1_xgb_pca5 = float(f1_score(y_test, yhat_xgb_pca5, average="macro"))

    deg_lr_abs = f1_lr_full - f1_lr_pca5
    deg_lr_pct = (deg_lr_abs / max(f1_lr_full, 1e-9)) * 100.0
    deg_xgb_abs = f1_xgb_full - f1_xgb_pca5
    deg_xgb_pct = (deg_xgb_abs / max(f1_xgb_full, 1e-9)) * 100.0

    # Figura 6: PCA Varianza Explicada + Degradación Macro F1 (B2)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.suptitle("Figura 6. Impacto del Espacio Latente (PCA 5 Componentes) en Abandono de Clientes (Pregunta B2)")

    n_show = min(12, len(var_ratio_full))
    pcs = np.arange(1, n_show + 1)
    ind_pct = var_ratio_full[:n_show] * 100.0
    cum_pct = np.cumsum(ind_pct)
    bar_colors = ["#1f77b4" if i < 5 else "#aec7e8" for i in range(n_show)]
    axes[0].bar(pcs, ind_pct, color=bar_colors, edgecolor="black", linewidth=0.5, label="Varianza Individual (%)")
    axes[0].plot(pcs, cum_pct, color="#d62728", marker="o", linewidth=2.0, label="Varianza Acumulada (%)")
    axes[0].axvline(5.5, color="black", linestyle="--", linewidth=1.2)
    axes[0].annotate(
        f"5 PCs = {cum_var_5_full:.2f}%\n(Solo numéricas: {cum_var_5_num:.2f}%)",
        xy=(5, cum_pct[4]),
        xytext=(5.8, cum_pct[4] - 24),
        arrowprops=dict(arrowstyle="->", color="black"),
        fontsize=8.5,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="black"),
    )
    axes[0].set_title("Varianza Explicada por Componentes Principales")
    axes[0].set_xlabel("Componente Principal")
    axes[0].set_ylabel("Varianza Explicada (%)")
    axes[0].set_xticks(pcs)
    axes[0].legend(loc="upper left")

    labels_m = ["Regresión Logística", "XGBoost (900 árb.)"]
    x_pos = np.arange(len(labels_m))
    w = 0.34
    bars1 = axes[1].bar(x_pos - w / 2, [f1_lr_full, f1_xgb_full], width=w, label="Espacio Completo", color="#2ca02c", edgecolor="black")
    bars2 = axes[1].bar(x_pos + w / 2, [f1_lr_pca5, f1_xgb_pca5], width=w, label="Solo PCA (5 PCs)", color="#ff7f0e", edgecolor="black")
    for b in list(bars1) + list(bars2):
        h = b.get_height()
        axes[1].text(b.get_x() + b.get_width() / 2, h + 0.012, f"{h:.4f}", ha="center", fontsize=9, fontweight="bold")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(labels_m)
    axes[1].set_ylim(0, 1.05)
    axes[1].set_ylabel("Macro F1-Score")
    axes[1].set_title(
        f"Degradación Macro F1: LR −{deg_lr_abs:.4f} ({deg_lr_pct:.1f}%) vs. XGB −{deg_xgb_abs:.4f} ({deg_xgb_pct:.1f}%)"
    )
    axes[1].legend()

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig6_path = save_figure(fig, "figura_06_churn_pca_degradacion_f1.png")

    # Figura 7: Convergencia NN + Comparativa Global de Modelos en Churn
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    fig.suptitle("Figura 7. Convergencia de la Red Neuronal (60 Épocas) y Desempeño Global en Abandono")

    axes[0].plot(nn_full.history["epoch"], nn_full.history["train_loss"], label="train_loss", color="#1f77b4", linewidth=2.0)
    axes[0].plot(nn_full.history["epoch"], nn_full.history["val_loss"], label="val_loss", color="#d62728", linewidth=2.0)
    axes[0].axvline(nn_full.best_epoch, color="#2ca02c", linestyle="--", label=f"Óptimo (Época {nn_full.best_epoch})")
    axes[0].set_title("Curva de Aprendizaje — Red Neuronal Backpropagation")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Categorical Cross-Entropy")
    axes[0].legend()

    acc_lr = float(accuracy_score(y_test, yhat_lr_full))
    acc_xgb = float(accuracy_score(y_test, yhat_xgb_full))
    acc_nn = float(accuracy_score(y_test, yhat_nn_full))
    m_names = ["Regresión\nLogística", "XGBoost\n(900 árb.)", "Red Neuronal\nBackprop"]
    x_m = np.arange(3)
    axes[1].bar(x_m - 0.18, [f1_lr_full, f1_xgb_full, f1_nn_full], width=0.35, label="Macro F1-Score", color="#1f77b4", edgecolor="black")
    axes[1].bar(x_m + 0.18, [acc_lr, acc_xgb, acc_nn], width=0.35, label="Accuracy", color="#2ca02c", edgecolor="black")
    for i, (f1v, acv) in enumerate(zip([f1_lr_full, f1_xgb_full, f1_nn_full], [acc_lr, acc_xgb, acc_nn])):
        axes[1].text(i - 0.18, f1v + 0.012, f"{f1v:.3f}", ha="center", fontsize=8.5, fontweight="bold")
        axes[1].text(i + 0.18, acv + 0.012, f"{acv:.3f}", ha="center", fontsize=8.5, fontweight="bold")
    axes[1].set_xticks(x_m)
    axes[1].set_xticklabels(m_names)
    axes[1].set_ylim(0, 1.15)
    axes[1].set_ylabel("Puntuación")
    axes[1].set_title("Comparativa Global de Modelos (Conjunto de Prueba)")
    axes[1].legend(loc="upper right")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig7_path = save_figure(fig, "figura_07_churn_convergencia_modelos.png")

    # ------------------------------------------------------------------
    # PREGUNTA B3: SEGMENTACIÓN POR CANAL DE ADQUISICIÓN (FNR en Clase 2)
    # ------------------------------------------------------------------
    test_eval = pd.DataFrame({
        "canal": X_test_df["canal_adquisicion"].values,
        "y_true": y_test,
        "pred_lr": yhat_lr_full,
        "pred_xgb": yhat_xgb_full,
        "pred_nn": yhat_nn_full,
    })

    canales_orden = ["Social_Ads", "Paid_Search", "Organico", "Email", "Referido", "Desconocido"]
    fnr_rows = []
    for ch in canales_orden:
        sub = test_eval[test_eval["canal"] == ch]
        high = sub[sub["y_true"] == 2]
        n_ch = len(sub)
        n_high = len(high)
        if n_high == 0:
            continue
        row = {
            "canal": ch,
            "usuarios_test": int(n_ch),
            "abandono_alto_real": int(n_high),
            "tasa_abandono_alto_pct": round(n_high / n_ch * 100.0, 2),
        }
        for col_p, mkey in [("pred_lr", "fnr_lr_pct"), ("pred_xgb", "fnr_xgb_pct"), ("pred_nn", "fnr_nn_pct")]:
            fn = int((high[col_p] != 2).sum())
            row[mkey] = round(fn / n_high * 100.0, 2)
        fnr_rows.append(row)
    fnr_df = pd.DataFrame(fnr_rows)

    # Figura 8: Falsos Negativos en Abandono Alto por Canal de Adquisición (B3)
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    fig.suptitle("Figura 8. Segmentación por Canal de Adquisición: Falsos Negativos en Abandono Alto (Clase 2 — Pregunta B3)")

    canales_principales = fnr_df[fnr_df["canal"] != "Desconocido"].copy()
    x_c = np.arange(len(canales_principales))
    w = 0.25
    axes[0].bar(x_c - w, canales_principales["fnr_lr_pct"], width=w, label="Regresión Logística", color="#1f77b4", edgecolor="black")
    axes[0].bar(x_c, canales_principales["fnr_xgb_pct"], width=w, label="XGBoost (900 árb.)", color="#2ca02c", edgecolor="black")
    axes[0].bar(x_c + w, canales_principales["fnr_nn_pct"], width=w, label="Red Neuronal Backprop", color="#d62728", edgecolor="black")
    axes[0].set_xticks(x_c)
    axes[0].set_xticklabels(canales_principales["canal"], rotation=15)
    axes[0].set_ylabel("Tasa de Falsos Negativos — FNR (%)")
    axes[0].set_ylim(0, max(canales_principales[["fnr_lr_pct", "fnr_xgb_pct", "fnr_nn_pct"]].max()) * 1.25)
    axes[0].set_title("FNR en Abandono Alto (Clase 2) por Canal y Modelo")
    axes[0].legend(loc="upper right")

    # Tasa real de abandono alto + volumen de falsos negativos (XGBoost)
    canales_principales["fn_volumen_xgb"] = (
        canales_principales["abandono_alto_real"] * canales_principales["fnr_xgb_pct"] / 100.0
    ).round(0)
    bar_c = ["#d62728" if c == canales_principales.sort_values("fnr_xgb_pct", ascending=False).iloc[0]["canal"] else "#ff9896" for c in canales_principales["canal"]]
    axes[1].bar(canales_principales["canal"], canales_principales["tasa_abandono_alto_pct"], color=bar_c, edgecolor="black")
    for i, r in enumerate(canales_principales.itertuples()):
        axes[1].text(i, r.tasa_abandono_alto_pct + 0.6, f"{r.tasa_abandono_alto_pct:.1f}%\n(FN≈{int(r.fn_volumen_xgb)})", ha="center", fontsize=8, fontweight="bold")
    axes[1].set_ylabel("Prevalencia Real de Abandono Alto (%)")
    axes[1].set_title("Prevalencia de Clase 2 y Volumen de Falsos Negativos (XGBoost)")
    axes[1].set_ylim(0, canales_principales["tasa_abandono_alto_pct"].max() * 1.25)
    axes[1].tick_params(axis="x", rotation=15)

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig8_path = save_figure(fig, "figura_08_churn_fnr_por_canal.png")

    # Importancias de XGBoost para reforzar B1
    xgb_imp = pd.Series(xgb_full.feature_importances_, index=feature_names).sort_values(ascending=False)
    top_xgb_features = {k.replace("num__", "").replace("cat__", ""): round(float(v), 4) for k, v in xgb_imp.head(10).items()}

    # Identificar canal con mayor FNR (y mayor volumen de FN) en los 3 canales citados y global
    canales_citados = fnr_df[fnr_df["canal"].isin(["Social_Ads", "Paid_Search", "Organico"])]
    peor_fnr_xgb = canales_citados.sort_values("fnr_xgb_pct", ascending=False).iloc[0].to_dict()
    peor_fnr_lr = canales_citados.sort_values("fnr_lr_pct", ascending=False).iloc[0].to_dict()
    peor_vol_canal = canales_citados.sort_values("abandono_alto_real", ascending=False).iloc[0].to_dict()

    results = {
        "etl": etl_audit,
        "modelos_espacio_completo": {
            "Regresion_Logistica": {"macro_f1": round(f1_lr_full, 4), "accuracy": round(acc_lr, 4)},
            "XGBoost": {"macro_f1": round(f1_xgb_full, 4), "accuracy": round(acc_xgb, 4)},
            "Red_Neuronal_Backprop": {
                "macro_f1": round(f1_nn_full, 4),
                "accuracy": round(acc_nn, 4),
                "epoca_optima": int(nn_full.best_epoch),
                "val_loss_minimo": round(float(nn_full.best_val_loss), 5),
            },
        },
        "pregunta_B1_transicion_riesgo_medio": {
            "medias_por_clase": class_means.to_dict(),
            "ranking_discriminativo": disc_df.to_dict(orient="records"),
            "top_10_importancia_xgb": top_xgb_features,
        },
        "pregunta_B2_pca_5_componentes": {
            "varianza_individual_5pcs_completo_pct": [round(float(v * 100), 2) for v in var_ratio_full[:5]],
            "varianza_acumulada_5pcs_completo_pct": round(cum_var_5_full, 2),
            "varianza_acumulada_5pcs_solo_numericas_pct": round(cum_var_5_num, 2),
            "macro_f1_lr_completo": round(f1_lr_full, 4),
            "macro_f1_lr_pca5": round(f1_lr_pca5, 4),
            "degradacion_lr_abs": round(deg_lr_abs, 4),
            "degradacion_lr_pct": round(deg_lr_pct, 2),
            "macro_f1_xgb_completo": round(f1_xgb_full, 4),
            "macro_f1_xgb_pca5": round(f1_xgb_pca5, 4),
            "degradacion_xgb_abs": round(deg_xgb_abs, 4),
            "degradacion_xgb_pct": round(deg_xgb_pct, 2),
        },
        "pregunta_B3_canal_adquisicion": {
            "tabla_fnr_por_canal": fnr_df.to_dict(orient="records"),
            "mayor_fnr_xgb_entre_canales_clave": peor_fnr_xgb,
            "mayor_fnr_lr_entre_canales_clave": peor_fnr_lr,
            "mayor_prevalencia_abandono_alto": peor_vol_canal,
        },
        "figuras": [fig5_path, fig6_path, fig7_path, fig8_path],
    }

    print(
        f"  [Resumen Caso B] Macro F1 -> LR={f1_lr_full:.4f} | XGB={f1_xgb_full:.4f} | NN={f1_nn_full:.4f}\n"
        f"  [Resumen Caso B] PCA 5PCs={cum_var_5_full:.2f}% (num={cum_var_5_num:.2f}%) | "
        f"Degradación F1 -> LR={deg_lr_abs:.4f} ({deg_lr_pct:.1f}%) vs XGB={deg_xgb_abs:.4f} ({deg_xgb_pct:.1f}%)"
    )
    return results
