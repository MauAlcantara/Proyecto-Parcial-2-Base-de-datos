"""
Orquestador Principal — Proyecto Parcial 2
Ejecuta las 3 Fases (ETL, Caracterización de Variables, Entrenamiento/Épocas/Resultados)
para los 3 casos de estudio:
  A. Detección de Fraude Financiero (fintech_fraud.db)
  B. Abandono de Clientes / Churn (ecommerce_churn_ltv.db)
  C. Estabilidad de Red Eléctrica (smart_grid_energy.db)

Genera:
  - 12 Figuras enumeradas en resultados/figuras/
  - Archivo JSON con todas las métricas exactas en resultados/metricas_globales.json
  - Reporte consolidado en Markdown en resultados/informe_resultados.md
"""

from __future__ import annotations
import argparse
import json
import time
from src.utils import configure_plots, ensure_dirs, save_json, RESULTS_DIR
from src.caso_a_fraude import run_caso_a
from src.caso_b_abandono import run_caso_b
from src.caso_c_red_electrica import run_caso_c


def write_markdown_summary(all_results: dict) -> str:
    """Genera un informe estructurado en Markdown con todos los resultados cuantitativos."""
    a = all_results["caso_a_fraude"]
    b = all_results["caso_b_abandono"]
    c = all_results["caso_c_red_electrica"]

    a1 = a["pregunta_A1_umbral"]
    a2 = a["pregunta_A2_no_linealidad"]
    a3 = a["pregunta_A3_ruido_etiqueta"]

    b1 = b["pregunta_B1_transicion_riesgo_medio"]
    b2 = b["pregunta_B2_pca_5_componentes"]
    b3 = b["pregunta_B3_canal_adquisicion"]

    c1 = c["pregunta_C1_sobrecarga_critica_nn"]
    c2 = c["pregunta_C2_pca_loadings_fisicos"]
    c3 = c["pregunta_C3_infraestructura"]

    top_b1 = b1["ranking_discriminativo"][:5]
    top_b1_lines = "\n".join(
        f"  - **{r['variable']}**: Media C0={r['media_clase_0']}, C1={r['media_clase_1']}, C2={r['media_clase_2']} "
        f"(|d| 0vs1={r['cohen_d_0_vs_1']}, |d| 1vs2={r['cohen_d_1_vs_2']}, AUC 0vs1={r['auc_0_vs_1']}, AUC 1vs2={r['auc_1_vs_2']})"
        for r in top_b1
    )

    fnr_lines = "\n".join(
        f"| {r['canal']} | {r['usuarios_test']:,} | {r['abandono_alto_real']:,} | {r['tasa_abandono_alto_pct']}% | "
        f"{r['fnr_lr_pct']}% | {r['fnr_xgb_pct']}% | {r['fnr_nn_pct']}% |"
        for r in b3["tabla_fnr_por_canal"]
    )

    rec80_info = a1.get("mejor_umbral_con_recall_mayor_80pct") or {}
    rec80_str = (
        f"**t = {rec80_info['threshold']}** (Recall={rec80_info['recall']*100:.2f}%, FPR={rec80_info['fpr']*100:.2f}%)"
        if "threshold" in rec80_info
        else "No alcanzado en la malla evaluada"
    )
    fpr15_info = a1.get("mejor_umbral_con_fpr_menor_1_5pct") or {}
    fpr15_str = (
        f"**t = {fpr15_info['threshold']}** (Recall={fpr15_info['recall']*100:.2f}%, FPR={fpr15_info['fpr']*100:.2f}%)"
        if "threshold" in fpr15_info
        else "No alcanzado en la malla evaluada"
    )

    md = f"""# Informe de Resultados Cuantitativos — Proyecto Parcial 2

**Docente:** M.C.C. Emmanuel Martínez Hernández  
**Tiempo total de ejecución:** {all_results['tiempo_total_seg']} s

---

## Caso A: Detección de Fraude Financiero (`fintech_fraud.db`)

### Fase 1: ETL
- Transacciones brutas en BD: **{a['etl']['transacciones_brutas_db']:,}** → Únicas limpias: **{a['etl']['transacciones_unicas_db']:,}** (duplicados eliminados: **{a['etl']['duplicados_transacciones_db']:,}**).
- Tasa de fraude global en BD: **{a['etl']['tasa_fraude_db_pct']}%**.
- Clientes: **{a['etl']['clientes_brutos']:,}** → **{a['etl']['clientes_limpios']:,}** | Comercios: **{a['etl']['comercios_brutos']:,}** → **{a['etl']['comercios_limpios']:,}**.
- Muestra estratificada de modelado: **{a['etl']['muestra_modelado']:,}** transacciones.

### Fase 3: Métricas de Modelos y Respuestas Analíticas
| Modelo | PR-AUC | ROC-AUC | F1 (umbral 0.5) |
|---|---:|---:|---:|
| Regresión Logística (`max_iter=250`) | {a['modelos']['Regresion_Logistica']['pr_auc']} | {a['modelos']['Regresion_Logistica']['roc_auc']} | {a['modelos']['Regresion_Logistica']['f1_umbral_05']} |
| XGBoost (`n_estimators=900, lr=0.05`) | {a['modelos']['XGBoost']['pr_auc']} | {a['modelos']['XGBoost']['roc_auc']} | {a['modelos']['XGBoost']['f1_umbral_05']} |
| Red Neuronal Backprop (`80 épocas`) | {a['modelos']['Red_Neuronal_Backprop']['pr_auc']} | {a['modelos']['Red_Neuronal_Backprop']['roc_auc']} | {a['modelos']['Red_Neuronal_Backprop']['f1_umbral_05']} |

- **A1 — Optimización de Umbral Operativo ({a1['modelo_evaluado']}):**
  - ¿Cumple simultáneamente Recall ≥ 80% y FPR < 1.5%?: **{a1['cumple_simultaneamente_rec80_fpr15']}** (rango factible: `{a1['rango_factible']}`).
  - Umbral óptimo recomendado: **t = {a1['umbral_optimo_recomendado']['threshold']}** → Recall = **{a1['umbral_optimo_recomendado']['recall']*100:.2f}%**, FPR = **{a1['umbral_optimo_recomendado']['fpr']*100:.2f}%**, Precision = **{a1['umbral_optimo_recomendado']['precision']*100:.2f}%**.
  - Comparativa solicitada:
    - **t = 0.65**: Recall = **{a1['evaluacion_umbral_065']['recall']*100:.2f}%**, FPR = **{a1['evaluacion_umbral_065']['fpr']*100:.2f}%**, Precision = **{a1['evaluacion_umbral_065']['precision']*100:.2f}%**.
    - **t = 0.82**: Recall = **{a1['evaluacion_umbral_082']['recall']*100:.2f}%**, FPR = **{a1['evaluacion_umbral_082']['fpr']*100:.2f}%**, Precision = **{a1['evaluacion_umbral_082']['precision']*100:.2f}%**.
  - Mejor umbral con FPR < 1.5%: {fpr15_str}.
  - Mejor umbral con Recall ≥ 80%: {rec80_str}.

- **A2 — No Linealidad del Riesgo:**
  - PR-AUC Regresión Logística: **{a2['pr_auc_regresion_logistica']}** → XGBoost: **{a2['pr_auc_xgboost']}** (**+{a2['mejora_abs_lr_a_xgb']}**, +{a2['mejora_rel_lr_a_xgb_pct']}%) | Red Neuronal: **{a2['pr_auc_red_neuronal']}** (**+{a2['mejora_abs_lr_a_nn']}**, +{a2['mejora_rel_lr_a_nn_pct']}%).

- **A3 — Resistencia al Ruido de Etiqueta (~1.5%):**
  - Óptimo de `val_loss`: **Época {a3['epoca_optima_val_loss']}** (`val_loss`={a3['val_loss_minimo']}, `train_loss`={a3['train_loss_en_optimo']}).
  - Inicio exacto de divergencia/sobreajuste al ruido: **Época {a3['epoca_inicio_divergencia']}**.
  - Época final ({a3['epocas_totales']}): `train_loss`={a3['train_loss_epoca_final']}, `val_loss`={a3['val_loss_epoca_final']} (brecha = {a3['brecha_final_val_minus_train']}).

---

## Caso B: Abandono de Clientes (`ecommerce_churn_ltv.db`)

### Fase 1: ETL
- Usuarios: **{b['etl']['usuarios_brutos']:,}** → **{b['etl']['usuarios_limpios']:,}** únicos (duplicados eliminados: **{b['etl']['duplicados_usuarios']:,}**).
- Agregación sobre **{b['etl']['sesiones_brutas']:,}** sesiones web y **{b['etl']['ordenes_brutas']:,}** órdenes de compra.

### Fase 3: Métricas de Modelos y Respuestas Analíticas
| Modelo | Macro F1 (Completo) | Accuracy (Completo) | Macro F1 (PCA 5 PCs) | Degradación F1 |
|---|---:|---:|---:|---:|
| Regresión Logística (`max_iter=250`) | {b['modelos_espacio_completo']['Regresion_Logistica']['macro_f1']} | {b['modelos_espacio_completo']['Regresion_Logistica']['accuracy']} | {b2['macro_f1_lr_pca5']} | −{b2['degradacion_lr_abs']} (−{b2['degradacion_lr_pct']}%) |
| XGBoost (`n_estimators=900, lr=0.05`) | {b['modelos_espacio_completo']['XGBoost']['macro_f1']} | {b['modelos_espacio_completo']['XGBoost']['accuracy']} | {b2['macro_f1_xgb_pca5']} | −{b2['degradacion_xgb_abs']} (−{b2['degradacion_xgb_pct']}%) |
| Red Neuronal Backprop (`60 épocas`, óptimo ep. {b['modelos_espacio_completo']['Red_Neuronal_Backprop']['epoca_optima']}) | {b['modelos_espacio_completo']['Red_Neuronal_Backprop']['macro_f1']} | {b['modelos_espacio_completo']['Red_Neuronal_Backprop']['accuracy']} | N/A | N/A |

- **B1 — Variables más discriminativas para Riesgo Medio (Clase 1):**
{top_b1_lines}

- **B2 — Impacto del Espacio Latente (PCA 5 componentes):**
  - Varianza explicada por primeros 5 PCs: **{b2['varianza_acumulada_5pcs_completo_pct']}%** (matriz completa) / **{b2['varianza_acumulada_5pcs_solo_numericas_pct']}%** (solo variables numéricas de comportamiento).
  - Degradación Macro F1: Regresión Logística cae **−{b2['degradacion_lr_abs']} ({b2['degradacion_lr_pct']}%)** frente a XGBoost que cae **−{b2['degradacion_xgb_abs']} ({b2['degradacion_xgb_pct']}%)**.

- **B3 — Falsos Negativos en Abandono Alto (Clase 2) por Canal de Adquisición:**

| Canal | Usuarios Test | Clase 2 Real | Prevalencia C2 | FNR LR | FNR XGBoost | FNR NN |
|---|---:|---:|---:|---:|---:|---:|
{fnr_lines}

---

## Caso C: Estabilidad de Red Eléctrica (`smart_grid_energy.db`)

### Fase 1: ETL
- Lecturas brutas en BD: **{c['etl']['lecturas_brutas_db']:,}** → Únicas: **{c['etl']['lecturas_unicas_db']:,}** (duplicados eliminados: **{c['etl']['duplicados_lecturas_db']:,}**).
- Registros de `voltaje_v` saneados con sufijo `' V'`: **{c['etl']['voltaje_registros_con_sufijo_V']:,}**.
- Umbrales de clase (`consumo_kwh`): Nominal `{c['etl']['umbrales_discretizacion_consumo_kwh']['clase_0_nominal']}`, Elevada `{c['etl']['umbrales_discretizacion_consumo_kwh']['clase_1_elevada']}`, Crítica `{c['etl']['umbrales_discretizacion_consumo_kwh']['clase_2_sobrecarga_critica']}`.

### Fase 3: Métricas de Modelos y Respuestas Analíticas
| Modelo | Macro F1 | Accuracy | Tasa Error (%) | Recall C2 Global | Precision C2 Global |
|---|---:|---:|---:|---:|---:|
| Regresión Logística (`max_iter=250`) | {c['modelos']['Regresion_Logistica']['macro_f1']} | {c['modelos']['Regresion_Logistica']['accuracy']} | {c['modelos']['Regresion_Logistica']['error_rate_pct']}% | {c['modelos']['Regresion_Logistica']['recall_clase_2_global']} | {c['modelos']['Regresion_Logistica']['precision_clase_2_global']} |
| XGBoost (`n_estimators=900, lr=0.05`) | {c['modelos']['XGBoost']['macro_f1']} | {c['modelos']['XGBoost']['accuracy']} | {c['modelos']['XGBoost']['error_rate_pct']}% | {c['modelos']['XGBoost']['recall_clase_2_global']} | {c['modelos']['XGBoost']['precision_clase_2_global']} |
| Red Neuronal Backprop (`60 épocas`) | {c['modelos']['Red_Neuronal_Backprop']['macro_f1']} | {c['modelos']['Red_Neuronal_Backprop']['accuracy']} | {c['modelos']['Red_Neuronal_Backprop']['error_rate_pct']}% | {c['modelos']['Red_Neuronal_Backprop']['recall_clase_2_global']} | {c['modelos']['Red_Neuronal_Backprop']['precision_clase_2_global']} |

- **C1 — Anticipación de Sobrecarga Crítica (Red Neuronal, Zonas Industriales & T > 30°C):**
  - Lecturas evaluadas: **{c1['n_lecturas_test']:,}** (eventos críticos reales: **{c1['eventos_criticos_reales_clase_2']:,}**).
  - **Recall (Sensibilidad) = {c1['recall_nn']*100:.2f}%** | **Precisión = {c1['precision_nn']*100:.2f}%** | **F1 = {c1['f1_nn']:.4f}**.

- **C2 — Dominancia Física en PCA:**
  - Varianza explicada: `{c2['varianza_explicada_pct']}`.
  - Componente principal dominante que separa Carga Nominal (0) vs. Carga Elevada (1): **{c2['componente_dominante_separacion_nominal_vs_elevada']}**.
  - Loadings: `{c2['loadings']}`.

- **C3 — Vulnerabilidad por Infraestructura (`< 2005` vs `≥ 2005`):**
  - Antiguas (`< 2005`): Error NN = **{c3['comparativa']['pre_2005']['error_nn_pct']}%**, Error XGB = **{c3['comparativa']['pre_2005']['error_xgb_pct']}%**, Frecuencia Crítica = **{c3['comparativa']['pre_2005']['frecuencia_eventos_criticos_pct']}%**, Ratio Consumo/Capacidad = **{c3['comparativa']['pre_2005']['ratio_consumo_capacidad_prom']}**.
  - Modernas (`≥ 2005`): Error NN = **{c3['comparativa']['moderna_2005_adelante']['error_nn_pct']}%**, Error XGB = **{c3['comparativa']['moderna_2005_adelante']['error_xgb_pct']}%**, Frecuencia Crítica = **{c3['comparativa']['moderna_2005_adelante']['frecuencia_eventos_criticos_pct']}%**, Ratio Consumo/Capacidad = **{c3['comparativa']['moderna_2005_adelante']['ratio_consumo_capacidad_prom']}**.
  - p-valor Chi² (Error NN): **{c3['chi2_pvalue_error_nn']}** | p-valor Chi² (Frecuencia Crítica): **{c3['chi2_pvalue_frecuencia_critica']}**.
"""
    out_path = RESULTS_DIR / "informe_resultados.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(md)
    return str(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Proyecto Parcial 2 — Pipeline ETL y ML")
    parser.add_argument(
        "--caso",
        choices=["all", "A", "B", "C"],
        default="all",
        help="Ejecuta todos los casos ('all') o un caso específico ('A', 'B', 'C').",
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=350_000,
        help="Tamaño de muestra estratificada para modelado por caso (por defecto 350,000).",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    ensure_dirs()
    configure_plots()

    json_file = RESULTS_DIR / "metricas_globales.json"
    all_results = {}
    if args.caso != "all" and json_file.exists():
        with open(json_file, "r", encoding="utf-8") as f:
            all_results = json.load(f)

    if args.caso in ("all", "A"):
        all_results["caso_a_fraude"] = run_caso_a(sample_size=args.sample_size, random_state=42)
    if args.caso in ("all", "B"):
        all_results["caso_b_abandono"] = run_caso_b(sample_size=args.sample_size, random_state=42)
    if args.caso in ("all", "C"):
        all_results["caso_c_red_electrica"] = run_caso_c(sample_size=args.sample_size, random_state=42)

    elapsed = round(time.perf_counter() - t0, 2)
    all_results["tiempo_total_seg"] = elapsed

    json_path = save_json(all_results, "metricas_globales.json")
    if all(k in all_results for k in ("caso_a_fraude", "caso_b_abandono", "caso_c_red_electrica")):
        md_path = write_markdown_summary(all_results)
    else:
        md_path = "(pendiente ejecutar los 3 casos)"

    print("\n" + "=" * 78)
    print(f"EJECUCIÓN COMPLETA ({args.caso}) EN {elapsed:.2f} s")
    print(f"Métricas JSON : {json_path}")
    print(f"Informe MD    : {md_path}")
    print("Figuras       : gráficas enumeradas en resultados/figuras/")
    print("=" * 78)


if __name__ == "__main__":
    main()
