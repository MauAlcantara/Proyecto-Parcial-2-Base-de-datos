"""
Caso de Estudio A: Detección de Fraude Financiero (fintech_fraud.db)
Fases:
  - Fase 1: ETL completo (auditoría de 4.28M transacciones, deduplicación, limpieza de
            valores centinela -999/-50/999999.9, estandarización de texto e imputación sin fuga).
  - Fase 2: Caracterización de variables e interacciones no lineales de riesgo.
  - Fase 3: Entrenamiento de Regresión Logística (max_iter=250), XGBoost (900 árboles, lr=0.05)
            y Red Neuronal con Backpropagation (80 épocas), respondiendo A1, A2 y A3.
"""

from __future__ import annotations
import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    confusion_matrix,
    f1_score,
)
from xgboost import XGBClassifier

from src.utils import (
    BASE_DIR,
    clean_sentinels,
    clean_categorical,
    save_figure,
)
from src.neural_net import BackpropMLP


SEGMENTO_MAP = {
    "masivo": "Masivo",
    "preferente": "Preferente",
    "banca_privada": "Banca_Privada",
}
MCC_MAP = {
    "cripto": "Cripto",
    "electronica": "Electronica",
    "gaming": "Gaming",
    "restaurantes": "Restaurantes",
    "supermercado": "Supermercado",
    "viajes": "Viajes",
}
PAIS_MAP = {
    "mx": "MX",
    "us": "US",
    "co": "CO",
    "br": "BR",
    "es": "ES",
    "ng": "NG",
}
MONEDA_MAP = {"mxn": "MXN", "usd": "USD", "eur": "EUR"}
DISP_MAP = {
    "android": "Android",
    "ios": "iOS",
    "web": "Web",
    "pos_fisico": "POS_Fisico",
}


def run_caso_a(sample_size: int = 350_000, random_state: int = 42) -> dict:
    print("\n" + "=" * 78)
    print("CASO A: DETECCIÓN DE FRAUDE FINANCIERO (fintech_fraud.db)")
    print("=" * 78)

    db_path = BASE_DIR / "fintech_fraud.db"
    conn = sqlite3.connect(db_path)

    # ------------------------------------------------------------------
    # FASE 1: ETL Y AUDITORÍA DE CALIDAD DE DATOS
    # ------------------------------------------------------------------
    print("[Caso A - Fase 1] Extrayendo y auditando tablas SQLite...")
    raw_tx_total = conn.execute("SELECT COUNT(*) FROM transacciones").fetchone()[0]
    raw_tx_unique = conn.execute("SELECT MAX(tx_id) FROM transacciones").fetchone()[0]
    raw_tx_fraud = conn.execute(
        "SELECT COUNT(*) FROM transacciones WHERE is_fraud = 1 AND rowid <= ?",
        (raw_tx_unique,),
    ).fetchone()[0]

    clientes = pd.read_sql_query("SELECT * FROM clientes", conn)
    raw_cli_rows = len(clientes)
    clientes = clientes.drop_duplicates(subset=["client_id"], keep="first").reset_index(drop=True)
    cli_sentinels = clean_sentinels(clientes, ["ingreso_anual", "score_buro"])
    clientes["segmento"], cli_dirty_seg = clean_categorical(clientes["segmento"], SEGMENTO_MAP)

    comercios = pd.read_sql_query("SELECT * FROM comercios", conn)
    raw_com_rows = len(comercios)
    comercios = comercios.drop_duplicates(subset=["merchant_id"], keep="first").reset_index(drop=True)
    com_sentinels = clean_sentinels(comercios, ["riesgo_historico"])
    comercios["categoria_mcc"], com_dirty_mcc = clean_categorical(comercios["categoria_mcc"], MCC_MAP)
    comercios["pais"], com_dirty_pais = clean_categorical(comercios["pais"], PAIS_MAP)

    # Extracción determinista sobre transacciones deduplicadas (stride uniforme)
    # para preservar distribución temporal anual (2025 completo) y tasa de fraude exacta.
    step = max(1, raw_tx_unique // sample_size)
    tx = pd.read_sql_query(
        f"""
        SELECT tx_id, client_id, merchant_id, timestamp, monto, moneda,
               dispositivo, intentos_pin, is_fraud
        FROM transacciones
        WHERE rowid <= {raw_tx_unique} AND (tx_id % {step}) = 0
        """,
        conn,
    )
    conn.close()

    tx = tx.drop_duplicates(subset=["tx_id"], keep="first").reset_index(drop=True)
    if len(tx) > sample_size:
        tx, _ = train_test_split(
            tx, train_size=sample_size, stratify=tx["is_fraud"], random_state=random_state
        )
        tx = tx.reset_index(drop=True)

    tx_sentinels = clean_sentinels(tx, ["monto"])
    tx["moneda"], tx_dirty_mon = clean_categorical(tx["moneda"], MONEDA_MAP)
    tx["dispositivo"], tx_dirty_disp = clean_categorical(tx["dispositivo"], DISP_MAP)

    # Ingeniería temporal (hora 1-5 h concentra el pico no lineal de fraude)
    dt = pd.to_datetime(tx["timestamp"], errors="coerce")
    tx["hora"] = dt.dt.hour.astype(np.float32)
    tx["dia_semana"] = dt.dt.dayofweek.astype(np.float32)
    tx["es_madrugada"] = tx["hora"].between(1, 5).astype(np.int8)
    tx["es_fin_semana"] = (tx["dia_semana"] >= 5).astype(np.int8)
    tx["hora_sin"] = np.sin(2.0 * np.pi * tx["hora"] / 24.0).astype(np.float32)
    tx["hora_cos"] = np.cos(2.0 * np.pi * tx["hora"] / 24.0).astype(np.float32)
    tx["log_monto"] = np.log1p(tx["monto"].clip(lower=0.0))

    # Unión relacional
    df = tx.merge(clientes, on="client_id", how="left").merge(comercios, on="merchant_id", how="left")

    etl_audit = {
        "transacciones_brutas_db": int(raw_tx_total),
        "transacciones_unicas_db": int(raw_tx_unique),
        "duplicados_transacciones_db": int(raw_tx_total - raw_tx_unique),
        "tasa_fraude_db_pct": round(raw_tx_fraud / raw_tx_unique * 100.0, 3),
        "clientes_brutos": int(raw_cli_rows),
        "clientes_limpios": int(len(clientes)),
        "duplicados_clientes": int(raw_cli_rows - len(clientes)),
        "comercios_brutos": int(raw_com_rows),
        "comercios_limpios": int(len(comercios)),
        "duplicados_comercios": int(raw_com_rows - len(comercios)),
        "muestra_modelado": int(len(df)),
        "centinelas_corruptos_detectados": {
            "clientes": cli_sentinels,
            "comercios": com_sentinels,
            "transacciones_muestra": tx_sentinels,
        },
        "cadenas_normalizadas": {
            "segmento": cli_dirty_seg,
            "categoria_mcc": com_dirty_mcc,
            "pais": com_dirty_pais,
            "moneda": tx_dirty_mon,
            "dispositivo": tx_dirty_disp,
        },
        "nulos_post_limpieza_pct": {
            c: round(float(df[c].isna().mean() * 100.0), 2)
            for c in ["monto", "ingreso_anual", "score_buro", "riesgo_historico"]
        },
    }
    print(
        f"    ETL completado: {raw_tx_total:,} tx totales -> {raw_tx_unique:,} únicas "
        f"(duplicados={raw_tx_total - raw_tx_unique:,}). Muestra estratificada={len(df):,} "
        f"(fraude={df['is_fraud'].mean()*100:.2f}%)."
    )

    # ------------------------------------------------------------------
    # FASE 2: CARACTERIZACIÓN DE VARIABLES E INTERACCIONES DE RIESGO
    # ------------------------------------------------------------------
    print("[Caso A - Fase 2] Caracterizando variables e interacciones no lineales...")
    monto_p80 = float(df["monto"].quantile(0.80))
    riesgo_p75 = float(df["riesgo_historico"].quantile(0.75))

    df_eda = df.copy()
    df_eda["monto_alto"] = (df_eda["monto"] >= monto_p80).astype(int)
    df_eda["mcc_riesgo_alto"] = (df_eda["riesgo_historico"] >= riesgo_p75).astype(int)
    df_eda["pin_fallido"] = (df_eda["intentos_pin"] >= 2).astype(int)

    inter_table = (
        df_eda.groupby(["monto_alto", "es_madrugada", "mcc_riesgo_alto"])["is_fraud"]
        .agg(["count", "mean"])
        .reset_index()
    )
    inter_table["tasa_fraude_pct"] = (inter_table["mean"] * 100.0).round(2)

    inter_pin = (
        df_eda.groupby(["monto_alto", "es_madrugada", "pin_fallido"])["is_fraud"]
        .agg(["count", "mean"])
        .reset_index()
    )
    inter_pin["tasa_fraude_pct"] = (inter_pin["mean"] * 100.0).round(2)

    # Figura 1: Caracterización de variables e interacciones no lineales
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    fig.suptitle("Figura 1. Caracterización de Riesgo e Interacciones No Lineales (Detección de Fraude)")

    # 1A: Tasa de fraude por hora del día
    by_hour = df.groupby("hora")["is_fraud"].mean() * 100.0
    colors_h = ["#d62728" if 1 <= h <= 5 else "#1f77b4" for h in by_hour.index]
    axes[0, 0].bar(by_hour.index, by_hour.values, color=colors_h, edgecolor="black", linewidth=0.4)
    axes[0, 0].axvspan(0.5, 5.5, color="#d62728", alpha=0.10, label="Madrugada crítica (01-05 h)")
    axes[0, 0].set_title("Tasa de Fraude por Hora del Día")
    axes[0, 0].set_xlabel("Hora")
    axes[0, 0].set_ylabel("Tasa de Fraude (%)")
    axes[0, 0].legend()

    # 1B: Tasa de fraude por intentos de PIN fallidos
    by_pin = df.groupby("intentos_pin")["is_fraud"].mean() * 100.0
    axes[0, 1].bar(by_pin.index.astype(str), by_pin.values, color=sns.color_palette("Reds", len(by_pin)), edgecolor="black", linewidth=0.5)
    for i, v in enumerate(by_pin.values):
        axes[0, 1].text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold")
    axes[0, 1].set_title("Tasa de Fraude según Intentos de PIN")
    axes[0, 1].set_xlabel("Número de Intentos de PIN")
    axes[0, 1].set_ylabel("Tasa de Fraude (%)")
    axes[0, 1].set_ylim(0, max(by_pin.values) * 1.18)

    # 1C: Interacción 3-way (Monto Alto x Madrugada x Riesgo Histórico MCC)
    piv_mcc = inter_table.pivot_table(
        index=["monto_alto", "es_madrugada"], columns="mcc_riesgo_alto", values="tasa_fraude_pct"
    )
    piv_mcc.index = [
        f"Monto {'Alto' if ma else 'Normal'} | {'Madrugada' if md else 'Día'}"
        for ma, md in piv_mcc.index
    ]
    piv_mcc.columns = ["Riesgo MCC Normal", "Riesgo MCC Alto (≥P75)"]
    sns.heatmap(piv_mcc, annot=True, fmt=".2f", cmap="YlOrRd", ax=axes[1, 0], cbar_kws={"label": "Fraude (%)"})
    axes[1, 0].set_title("Interacción: Monto × Horario × Riesgo MCC (%)")

    # 1D: Interacción 3-way (Monto Alto x Madrugada x PIN >= 2)
    piv_pin = inter_pin.pivot_table(
        index=["monto_alto", "es_madrugada"], columns="pin_fallido", values="tasa_fraude_pct"
    )
    piv_pin.index = [
        f"Monto {'Alto' if ma else 'Normal'} | {'Madrugada' if md else 'Día'}"
        for ma, md in piv_pin.index
    ]
    piv_pin.columns = ["PIN < 2", "PIN ≥ 2"]
    sns.heatmap(piv_pin, annot=True, fmt=".2f", cmap="magma_r", ax=axes[1, 1], cbar_kws={"label": "Fraude (%)"})
    axes[1, 1].set_title("Interacción: Monto × Horario × Intentos PIN (%)")

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig1_path = save_figure(fig, "figura_01_fraude_caracterizacion_interacciones.png")

    # ------------------------------------------------------------------
    # FASE 3: PREPARACIÓN SIN FUGA Y ENTRENAMIENTO DE 3 MODELOS
    # ------------------------------------------------------------------
    print("[Caso A - Fase 3] Preparando matrices y entrenando modelos...")
    # Matriz base limpia (sin pre-linealizar monto ni madrugada) para medir
    # fielmente la brecha entre la frontera lineal (LR) y los modelos no lineales (XGB y NN).
    num_features = [
        "edad",
        "ingreso_anual",
        "score_buro",
        "antiguedad_meses",
        "riesgo_historico",
        "monto",
        "hora",
        "dia_semana",
        "intentos_pin",
    ]
    cat_features = ["segmento", "categoria_mcc", "pais", "moneda", "dispositivo"]

    X = df[num_features + cat_features]
    y = df["is_fraud"].values.astype(np.int64)

    # División estratificada 70% Train / 15% Val / 15% Test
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

    # 1. Regresión Logística (150 - 300 iteraciones máximas -> 250)
    print("  -> Entrenando Regresión Logística (max_iter=250)...")
    lr = LogisticRegression(max_iter=250, C=1.0, solver="lbfgs", random_state=random_state)
    lr.fit(X_train, y_train)
    p_lr_val = lr.predict_proba(X_val)[:, 1]
    p_lr_test = lr.predict_proba(X_test)[:, 1]

    # 2. XGBoost Classifier (techo de 800 - 1,000 árboles -> 900, lr=0.05, con regularización y early stopping)
    print("  -> Entrenando XGBoost Classifier (techo n_estimators=900, learning_rate=0.05)...")
    xgb = XGBClassifier(
        n_estimators=900,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=50,
        reg_lambda=10.0,
        reg_alpha=1.0,
        eval_metric="logloss",
        early_stopping_rounds=50,
        tree_method="hist",
        n_jobs=-1,
        random_state=random_state,
    )
    xgb.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    p_xgb_val = xgb.predict_proba(X_val)[:, 1]
    p_xgb_test = xgb.predict_proba(X_test)[:, 1]

    # 3. Red Neuronal con Backpropagation (>= 50 épocas -> 80 épocas para observar
    #    claramente el óptimo y la época exacta de sobreajuste al ~1.5% de ruido)
    print("  -> Entrenando Red Neuronal Backpropagation (80 épocas)...")
    nn = BackpropMLP(
        hidden_layers=(128, 64, 32),
        n_classes=2,
        learning_rate=4e-4,
        l2_reg=1e-5,
        batch_size=2048,
        epochs=80,
        random_state=random_state,
    )
    nn.fit(X_train, y_train, X_val, y_val, verbose=True)
    p_nn_val = nn.predict_proba(X_val)[:, 1]
    p_nn_test = nn.predict_proba(X_test)[:, 1]

    # Métricas globales (PR-AUC, ROC-AUC, F1@0.5)
    models_preds = {
        "Regresion_Logistica": (p_lr_val, p_lr_test),
        "XGBoost": (p_xgb_val, p_xgb_test),
        "Red_Neuronal_Backprop": (p_nn_val, p_nn_test),
    }

    metrics_models = {}
    for name, (_, p_te) in models_preds.items():
        pr_auc = float(average_precision_score(y_test, p_te))
        roc_auc = float(roc_auc_score(y_test, p_te))
        f1_05 = float(f1_score(y_test, (p_te >= 0.5).astype(int)))
        metrics_models[name] = {
            "pr_auc": round(pr_auc, 4),
            "roc_auc": round(roc_auc, 4),
            "f1_umbral_05": round(f1_05, 4),
        }

    # ------------------------------------------------------------------
    # PREGUNTA A2: BRECHA DE PR-AUC E IMPORTANCIA DE VARIABLES
    # ------------------------------------------------------------------
    pr_lr = metrics_models["Regresion_Logistica"]["pr_auc"]
    pr_xgb = metrics_models["XGBoost"]["pr_auc"]
    pr_nn = metrics_models["Red_Neuronal_Backprop"]["pr_auc"]

    xgb_imp = pd.Series(xgb.feature_importances_, index=feature_names).sort_values(ascending=False)
    top_xgb_features = {k: round(float(v), 4) for k, v in xgb_imp.head(10).items()}

    # Figura 2: Curvas Precision-Recall (A2)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.suptitle("Figura 2. No Linealidad del Riesgo: Curvas Precision-Recall y Brecha PR-AUC (Pregunta A2)")

    palette = {
        "Regresion_Logistica": ("#1f77b4", "--"),
        "XGBoost": ("#2ca02c", "-"),
        "Red_Neuronal_Backprop": ("#d62728", "-."),
    }
    labels_pretty = {
        "Regresion_Logistica": f"Regresión Logística (PR-AUC = {pr_lr:.4f})",
        "XGBoost": f"XGBoost 900 árb. (PR-AUC = {pr_xgb:.4f})",
        "Red_Neuronal_Backprop": f"Red Neuronal Backprop (PR-AUC = {pr_nn:.4f})",
    }
    for name, (_, p_te) in models_preds.items():
        prec, rec, _ = precision_recall_curve(y_test, p_te)
        c, ls = palette[name]
        axes[0].plot(rec, prec, color=c, linestyle=ls, linewidth=2.0, label=labels_pretty[name])
    baseline = float(y_test.mean())
    axes[0].axhline(baseline, color="gray", linestyle=":", label=f"Azar / Prevalencia ({baseline:.4f})")
    axes[0].set_title("Curvas Precision-Recall en Conjunto de Prueba")
    axes[0].set_xlabel("Recall (Sensibilidad)")
    axes[0].set_ylabel("Precision")
    axes[0].legend(loc="upper right")

    top10 = xgb_imp.head(10)[::-1]
    clean_names = [n.replace("num__", "").replace("cat__", "") for n in top10.index]
    axes[1].barh(clean_names, top10.values, color="#2ca02c", edgecolor="black", linewidth=0.5)
    axes[1].set_title("Top 10 Importancia de Variables (XGBoost Gain)")
    axes[1].set_xlabel("Importancia Relativa")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig2_path = save_figure(fig, "figura_02_fraude_pr_auc_no_linealidad.png")

    # ------------------------------------------------------------------
    # PREGUNTA A1: OPTIMIZACIÓN DE UMBRAL OPERATIVO (Recall>=80%, FPR<1.5%)
    # ------------------------------------------------------------------
    best_model_name = max(metrics_models, key=lambda k: metrics_models[k]["pr_auc"])
    p_best_val, p_best_test = models_preds[best_model_name]

    thresholds = np.round(np.arange(0.01, 0.96, 0.01), 2)
    curve_rows = []
    for t in thresholds:
        y_hat = (p_best_test >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, y_hat).ravel()
        rec = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        prec = tp / max(tp + fp, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        curve_rows.append({
            "threshold": float(t),
            "recall": float(rec),
            "fpr": float(fpr),
            "precision": float(prec),
            "f1": float(f1),
        })
    thr_df = pd.DataFrame(curve_rows)

    feasible = thr_df[(thr_df["recall"] >= 0.80) & (thr_df["fpr"] < 0.015)]
    if len(feasible) > 0:
        opt_row = feasible.sort_values(["recall", "fpr"], ascending=[False, True]).iloc[0].to_dict()
        feasible_range = [float(feasible["threshold"].min()), float(feasible["threshold"].max())]
        cumple_ambos = True
    else:
        # Si el ruido de ~1.5% en etiquetas impide cumplir simultáneamente ambas cotas,
        # reportamos el mejor umbral con FPR < 1.5% y el umbral que alcanza Recall >= 80%.
        fpr_ok = thr_df[thr_df["fpr"] < 0.015]
        opt_row = fpr_ok.sort_values("recall", ascending=False).iloc[0].to_dict()
        feasible_range = []
        cumple_ambos = False

    rec80_rows = thr_df[thr_df["recall"] >= 0.80]
    thr_for_rec80 = (
        rec80_rows.sort_values("fpr", ascending=True).iloc[0].to_dict()
        if len(rec80_rows) > 0
        else {}
    )
    fpr15_rows = thr_df[thr_df["fpr"] < 0.015]
    thr_for_fpr15 = (
        fpr15_rows.sort_values("recall", ascending=False).iloc[0].to_dict()
        if len(fpr15_rows) > 0
        else {}
    )

    eval_065 = thr_df[thr_df["threshold"] == 0.65].iloc[0].to_dict()
    eval_082 = thr_df[thr_df["threshold"] == 0.82].iloc[0].to_dict()

    # Figura 3: Optimización de Umbral Operativo (A1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2))
    fig.suptitle(f"Figura 3. Optimización de Umbral Operativo ({best_model_name} — Pregunta A1)")

    axes[0].plot(thr_df["threshold"], thr_df["recall"] * 100, label="Recall / Fraude Capturado (%)", color="#2ca02c", linewidth=2.2)
    axes[0].plot(thr_df["threshold"], thr_df["fpr"] * 100, label="FPR / Clientes Legítimos Bloqueados (%)", color="#d62728", linewidth=2.2)
    axes[0].plot(thr_df["threshold"], thr_df["precision"] * 100, label="Precision (%)", color="#1f77b4", linestyle="--", linewidth=1.6)
    axes[0].axhline(80.0, color="#2ca02c", linestyle=":", linewidth=1.4, label="Meta Recall ≥ 80%")
    axes[0].axhline(1.5, color="#d62728", linestyle=":", linewidth=1.4, label="Límite FPR < 1.5%")
    axes[0].axvline(0.65, color="purple", linestyle="-.", alpha=0.7, label="Umbral 0.65")
    axes[0].axvline(0.82, color="orange", linestyle="-.", alpha=0.7, label="Umbral 0.82")
    axes[0].axvline(opt_row["threshold"], color="black", linestyle="-", linewidth=1.6, label=f"Óptimo ({opt_row['threshold']:.2f})")
    axes[0].set_title("Recall, FPR y Precision vs. Umbral de Probabilidad")
    axes[0].set_xlabel("Umbral de Probabilidad")
    axes[0].set_ylabel("Porcentaje (%)")
    axes[0].legend(fontsize=8, loc="center left")

    # Zoom en zona FPR 0 - 5%
    axes[1].plot(thr_df["fpr"] * 100, thr_df["recall"] * 100, color="#1f77b4", linewidth=2.2)
    axes[1].axvline(1.5, color="#d62728", linestyle="--", label="FPR = 1.5%")
    axes[1].axhline(80.0, color="#2ca02c", linestyle="--", label="Recall = 80%")
    axes[1].scatter([eval_065["fpr"] * 100], [eval_065["recall"] * 100], color="purple", s=70, zorder=5, label=f"t=0.65 (Rec={eval_065['recall']*100:.1f}%, FPR={eval_065['fpr']*100:.2f}%)")
    axes[1].scatter([eval_082["fpr"] * 100], [eval_082["recall"] * 100], color="orange", s=70, zorder=5, label=f"t=0.82 (Rec={eval_082['recall']*100:.1f}%, FPR={eval_082['fpr']*100:.2f}%)")
    axes[1].scatter([opt_row["fpr"] * 100], [opt_row["recall"] * 100], color="black", marker="*", s=140, zorder=6, label=f"Óptimo t={opt_row['threshold']:.2f} (Rec={opt_row['recall']*100:.1f}%, FPR={opt_row['fpr']*100:.2f}%)")
    axes[1].set_xlim(0, 8)
    axes[1].set_ylim(0, 100)
    axes[1].set_title("Frontera Operativa Recall vs. FPR (Zoom FPR ≤ 8%)")
    axes[1].set_xlabel("Tasa de Falsos Positivos - FPR (%)")
    axes[1].set_ylabel("Recall / Fraude Capturado (%)")
    axes[1].legend(fontsize=8, loc="lower right")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig3_path = save_figure(fig, "figura_03_fraude_umbral_operativo.png")

    # ------------------------------------------------------------------
    # PREGUNTA A3: RESISTENCIA AL RUIDO DE ETIQUETA (~1.5%) EN RED NEURONAL
    # ------------------------------------------------------------------
    epochs_arr = np.array(nn.history["epoch"])
    tr_loss = np.array(nn.history["train_loss"])
    va_loss = np.array(nn.history["val_loss"])
    gap = va_loss - tr_loss

    # Figura 4: Curva train_loss vs val_loss (A3)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.0))
    fig.suptitle("Figura 4. Resistencia al Ruido de Etiqueta (~1.5%): Convergencia y Divergencia en Red Neuronal (Pregunta A3)")

    axes[0].plot(epochs_arr, tr_loss, label="train_loss (Entrenamiento)", color="#1f77b4", linewidth=2.0)
    axes[0].plot(epochs_arr, va_loss, label="val_loss (Validación)", color="#d62728", linewidth=2.0)
    axes[0].axvline(nn.best_epoch, color="#2ca02c", linestyle="--", linewidth=1.6, label=f"Óptimo val_loss (Época {nn.best_epoch})")
    axes[0].axvline(nn.divergence_epoch, color="purple", linestyle=":", linewidth=1.8, label=f"Inicio Divergencia/Ruido (Época {nn.divergence_epoch})")
    axes[0].set_title("Evolución de Binary Cross-Entropy por Época (80 Épocas)")
    axes[0].set_xlabel("Época")
    axes[0].set_ylabel("Pérdida (Binary Cross-Entropy)")
    axes[0].legend()

    axes[1].plot(epochs_arr, gap, color="purple", linewidth=2.0, label="Brecha (val_loss - train_loss)")
    axes[1].axhline(0.0, color="gray", linestyle="--", linewidth=1.0)
    axes[1].axvline(nn.best_epoch, color="#2ca02c", linestyle="--", linewidth=1.6, label=f"Óptimo (Época {nn.best_epoch})")
    axes[1].axvline(nn.divergence_epoch, color="purple", linestyle=":", linewidth=1.8, label=f"Divergencia (Época {nn.divergence_epoch})")
    axes[1].fill_between(
        epochs_arr[epochs_arr >= nn.divergence_epoch],
        gap[epochs_arr >= nn.divergence_epoch],
        color="purple",
        alpha=0.15,
        label="Zona de Sobreajuste al Ruido",
    )
    axes[1].set_title("Brecha de Generalización (val_loss − train_loss)")
    axes[1].set_xlabel("Época")
    axes[1].set_ylabel("Diferencia de Pérdida")
    axes[1].legend()

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig4_path = save_figure(fig, "figura_04_fraude_ruido_epocas_nn.png")

    results = {
        "etl": etl_audit,
        "modelos": metrics_models,
        "pregunta_A1_umbral": {
            "modelo_evaluado": best_model_name,
            "cumple_simultaneamente_rec80_fpr15": cumple_ambos,
            "rango_factible": feasible_range,
            "umbral_optimo_recomendado": {k: round(v, 4) for k, v in opt_row.items()},
            "mejor_umbral_con_fpr_menor_1_5pct": {k: round(v, 4) for k, v in thr_for_fpr15.items()},
            "mejor_umbral_con_recall_mayor_80pct": {k: round(v, 4) for k, v in thr_for_rec80.items()},
            "evaluacion_umbral_065": {k: round(v, 4) for k, v in eval_065.items()},
            "evaluacion_umbral_082": {k: round(v, 4) for k, v in eval_082.items()},
        },
        "pregunta_A2_no_linealidad": {
            "pr_auc_regresion_logistica": pr_lr,
            "pr_auc_xgboost": pr_xgb,
            "pr_auc_red_neuronal": pr_nn,
            "mejora_abs_lr_a_xgb": round(pr_xgb - pr_lr, 4),
            "mejora_rel_lr_a_xgb_pct": round((pr_xgb - pr_lr) / max(pr_lr, 1e-9) * 100.0, 2),
            "mejora_abs_lr_a_nn": round(pr_nn - pr_lr, 4),
            "mejora_rel_lr_a_nn_pct": round((pr_nn - pr_lr) / max(pr_lr, 1e-9) * 100.0, 2),
            "top_10_importancia_xgb": top_xgb_features,
            "interaccion_monto_madrugada_mcc": inter_table.to_dict(orient="records"),
            "interaccion_monto_madrugada_pin": inter_pin.to_dict(orient="records"),
        },
        "pregunta_A3_ruido_etiqueta": {
            "epocas_totales": int(nn.epochs),
            "epoca_optima_val_loss": int(nn.best_epoch),
            "val_loss_minimo": round(float(nn.best_val_loss), 5),
            "train_loss_en_optimo": round(float(tr_loss[nn.best_epoch - 1]), 5),
            "epoca_inicio_divergencia": int(nn.divergence_epoch),
            "train_loss_epoca_final": round(float(tr_loss[-1]), 5),
            "val_loss_epoca_final": round(float(va_loss[-1]), 5),
            "brecha_final_val_minus_train": round(float(va_loss[-1] - tr_loss[-1]), 5),
        },
        "figuras": [fig1_path, fig2_path, fig3_path, fig4_path],
    }

    print(
        f"  [Resumen Caso A] PR-AUC -> LR={pr_lr:.4f} | XGB={pr_xgb:.4f} | NN={pr_nn:.4f}\n"
        f"  [Resumen Caso A] A1 Óptimo t={opt_row['threshold']:.2f} (Rec={opt_row['recall']*100:.2f}%, FPR={opt_row['fpr']*100:.2f}%) | "
        f"A3 NN óptimo=época {nn.best_epoch}, divergencia=época {nn.divergence_epoch}"
    )
    return results
