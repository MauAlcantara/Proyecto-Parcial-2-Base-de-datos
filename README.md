# Proyecto Parcial 2 — Analítica Predictiva y Machine Learning sobre Bases de Datos Relacionales

**Docente:** M.C.C. Emmanuel Martínez Hernández  
**Lenguaje y Ecosistema:** Python 3.13, SQLite3, Pandas, NumPy, Scikit-Learn, XGBoost, SciPy, Matplotlib/Seaborn

---

## 1. Descripción General

Este repositorio implementa de forma modular, reproducible y libre de fuga de datos (*data leakage*) las tres fases metodológicas (**Fase 1: ETL**, **Fase 2: Caracterización de Variables** y **Fase 3: Entrenamiento, Épocas y Resultados**) aplicadas a tres bases de datos relacionales SQLite a gran escala:

| Caso | Base de Datos | Dominio | Problema | Volumen Bruto Principal |
|---|---|---|---|---|
| **A** | `fintech_fraud.db` | FinTech / Banca | Clasificación binaria desbalanceada con ~1.5% ruido de etiqueta | 4,284,000 transacciones |
| **B** | `ecommerce_churn_ltv.db` | E-Commerce / LTV | Clasificación multiclase (Riesgo Bajo / Medio / Alto) + PCA | 804,000 usuarios + 4.59M eventos |
| **C** | `smart_grid_energy.db` | Energía / Smart Grid | Clasificación multiclase de estabilidad de carga + PCA físico | 4,590,000 lecturas + 808k clima |

---

## 2. Estructura del Repositorio

```text
Proyecto Parcial 2/
├── main.py                         # Orquestador CLI (--caso all|A|B|C, --sample-size)
├── requirements.txt                # Dependencias reproducibles
├── .gitignore                      # Exclusión de archivos .db (>100 MB) y cachés
├── README.md                       # Documentación técnica completa
├── src/
│   ├── __init__.py
│   ├── utils.py                    # Limpieza de centinelas, normalización de texto, figuras y JSON
│   ├── neural_net.py               # Red Neuronal Artificial (MLP) con Backpropagation explícito en NumPy + Adam
│   ├── caso_a_fraude.py            # Pipeline completo Caso A (fintech_fraud.db) + Figuras 1–4
│   ├── caso_b_abandono.py          # Pipeline completo Caso B (ecommerce_churn_ltv.db) + Figuras 5–8
│   └── caso_c_red_electrica.py     # Pipeline completo Caso C (smart_grid_energy.db) + Figuras 9–12
└── resultados/
    ├── metricas_globales.json      # Métricas cuantitativas completas y reproducibles
    ├── informe_resultados.md       # Resumen consolidado listo para documentación PDF
    └── figuras/                    # 12 gráficas enumeradas en alta resolución (180 DPI)
```

---

## 3. Instalación y Ejecución

1. Colocar los tres archivos SQLite (`fintech_fraud.db`, `ecommerce_churn_ltv.db`, `smart_grid_energy.db`) en la raíz del proyecto (no se versionan en Git por superar el límite de 100 MB de GitHub).
2. Instalar dependencias:
   ```bash
   pip install -r requirements.txt
   ```
3. Ejecutar el pipeline completo (Casos A, B y C):
   ```bash
   python main.py
   ```
   También es posible ejecutar un caso específico:
   ```bash
   python main.py --caso A
   python main.py --caso B
   python main.py --caso C
   ```

---

## 4. Criterios de Convergencia y Modelos Implementados

Todos los casos evalúan los tres modelos exigidos bajo particiones estratificadas **70% Entrenamiento / 15% Validación / 15% Prueba**, ajustando imputadores (`SimpleImputer(median)`), escaladores (`StandardScaler`), `OneHotEncoder` y transformaciones `PCA` **exclusivamente sobre entrenamiento** para garantizar cero fuga de datos:

1. **Regresión Logística (`LogisticRegression`)**: `max_iter=250` (dentro del rango obligatorio de 150 a 300 iteraciones máximas), optimizador `lbfgs`.
2. **XGBoost Classifier (`XGBClassifier`)**: techo de `n_estimators=900` árboles (dentro del rango obligatorio de 800 a 1,000), `learning_rate=0.05`, método `hist` (con regularización y *early stopping* sobre validación en Caso A para mitigar ruido de etiqueta).
3. **Red Neuronal con Backpropagation (`BackpropMLP` en `src/neural_net.py`)**: arquitectura `[128, 64, 32]` con activación ReLU, inicialización He/Xavier, optimizador Adam por mini-lotes y retropropagación explícita de gradientes; entrenada durante **80 épocas en Caso A** y **60 épocas en Casos B y C** (cumpliendo el mínimo obligatorio de 50 épocas), registrando `train_loss` y `val_loss` en cada época y restaurando los pesos del óptimo de validación.

---

## 5. Fase 1: Resumen de Auditoría ETL

Se detectaron y sanearon sistemáticamente cuatro patrones de suciedad en las tres bases de datos:
1. **Registros duplicados exactos por llave primaria**: 84,000 en `transacciones`, 2,500 en `clientes`, 250 en `comercios`, 4,000 en `usuarios`, 60,000 en `sesiones_web`, 30,000 en `ordenes_compra`, 8,000 en `telemetria_clima` y 90,000 en `lecturas_medidores`.
2. **Valores centinela corruptos** (`-999.0`, `-50.0`, `999999.9` en ~1.5% de las mediciones numéricas) convertidos a `NaN` para imputación estadística sin sesgo.
3. **Cadenas categóricas inconsistentes** (~5% con espacios externos y minúsculas, ej. `'  masivo '`, `'  social_ads '`, `'  norte_industrial '`) normalizadas a su catálogo canónico.
4. **Anomalías estructurales específicas**:
   - En `smart_grid_energy.db`, la columna `voltaje_v` estaba almacenada como `TEXT` e incluía sufijos `' V'` (ej. `'218.77 V'`, `'999999.9 V'`), saneados antes del parseo numérico y detección de centinelas.
   - En `telemetria_clima`, existían en promedio ~5.74 lecturas por combinación `(zona, hora_idx)`, por lo que se agregó previamente por promedio limpio para evitar explosión cartesiana al unir con `lecturas_medidores`.

---

## 6. Resultados Cuantitativos y Respuestas Analíticas

### Caso A — Detección de Fraude Financiero (`fintech_fraud.db`)

| Modelo | PR-AUC | ROC-AUC | F1 (umbral 0.5) |
|---|---:|---:|---:|
| Regresión Logística (`max_iter=250`) | 0.1930 | 0.7011 | 0.0446 |
| XGBoost (`techo n_estimators=900, lr=0.05`) | **0.2271** | **0.7272** | 0.0611 |
| Red Neuronal Backpropagation (`80 épocas`) | 0.2023 | 0.7073 | **0.0680** |

- **A1 (Optimización de Umbral Operativo):** Debido a la naturaleza estocástica de los datos y el ~1.5% de ruido de etiqueta invertida, **ningún umbral satisface simultáneamente Recall ≥ 80% y FPR < 1.5%**. Con el mejor modelo (XGBoost):
  - Umbral **0.65**: Recall = **0.85%**, FPR = **0.01%**, Precisión = **81.82%**.
  - Umbral **0.82**: Recall = **0.00%**, FPR = **0.00%** (demasiado restrictivo).
  - Máximo Recall respetando **FPR < 1.5%**: **t = 0.27** → Recall = **14.39%**, FPR = **1.37%**, Precisión = **40.93%**.
  - Mínimo FPR alcanzando **Recall ≥ 80%**: **t = 0.03** → Recall = **89.29%**, FPR = **71.57%**.
- **A2 (No Linealidad del Riesgo):** Al pasar de la frontera lineal de Regresión Logística (`PR-AUC = 0.1930`) a **XGBoost** (`0.2271`) se obtiene una mejora de **+0.0341 (+17.67% relativo)**, y a la **Red Neuronal** (`0.2023`) una mejora de **+0.0093 (+4.82%)**. La brecha se explica por relaciones no lineales (pico escalonado de fraude de ~11.2% entre **01:00 y 05:59 h** vs. ~4.9% resto del día) e interacciones multiplicativas: combinar **Monto Alto + Madrugada + Riesgo MCC ≥ P75** eleva el fraude del **3.68%** basal al **23.14%** (6.3×), y combinar **Monto Alto + Madrugada + PIN ≥ 2** lo dispara al **52.72%** (15.8×).
- **A3 (Resistencia al Ruido de Etiqueta ~1.5%):** La Red Neuronal alcanza su óptimo de validación en la **Época 15** (`val_loss = 0.21007`, `train_loss = 0.20805`) y comienza a sobreajustar el ruido de forma sostenida a partir de la **Época 16**, divergiendo progresivamente hasta la Época 80 (`train_loss = 0.19471` vs. `val_loss = 0.21809`).

---

### Caso B — Abandono de Clientes (`ecommerce_churn_ltv.db`)

| Modelo | Macro F1 (Completo) | Accuracy | Macro F1 (PCA 5 PCs) | Degradación F1 |
|---|---:|---:|---:|---:|
| Regresión Logística (`max_iter=250`) | 0.8460 | 0.8563 | 0.8100 | −0.0360 (−4.26%) |
| XGBoost (`n_estimators=900, lr=0.05`) | 0.8652 | 0.8735 | 0.8279 | −0.0373 (−4.31%) |
| Red Neuronal Backpropagation (`60 épocas`, óptimo ep. 19) | **0.8657** | **0.8745** | — | — |

- **B1 (Detección Temprana de Riesgo Medio — Clase 1):** Las variables agregadas más discriminativas (por tamaño de efecto `|d de Cohen|` y ganancia en XGBoost) para separar Clase 1 de Clase 0 antes de escalar a Clase 2 son:
  1. `calificacion_promedio` (C0=4.57 → C1=3.84 → C2=3.00; `|d|` 0vs1=1.39, 1vs2=1.42)
  2. `paginas_promedio` (7.50 → 5.51 → 3.53; `|d|` 0vs1=1.27, 1vs2=1.53)
  3. `dias_envio_prom` (2.31 → 4.02 → 5.80 días; `|d|` 0vs1=1.31, 1vs2=1.05)
  4. `duracion_promedio_sesion` (284.2 → 227.4 → 170.7 s; `|d|` 0vs1=0.59, 1vs2=0.67)
  5. `tasa_rebote` (18.0% → 34.0% → 50.1%; `|d|` 0vs1=0.63, 1vs2=0.56)
  6. `tasa_devoluciones` (4.0% → 13.0% → 22.0%; `|d|` 0vs1=0.43, 1vs2=0.31)
- **B2 (Impacto del Espacio Latente — PCA 5 PCs):** Los primeros 5 componentes principales explican **57.55%** de la varianza total (**60.48%** sobre variables numéricas puras). Al entrenar únicamente con esos 5 componentes, la Regresión Logística degrada su Macro F1 en **−0.0360 (−4.26%)** y XGBoost en **−0.0373 (−4.31%)**; ambos pierden una proporción similar, manteniendo XGBoost una ventaja neta de +0.0179 sobre LR en el espacio reducido.
- **B3 (Segmentación por Canal de Adquisición):** Entre los canales clave (`Social_Ads`, `Paid_Search`, `Organico`), **`Paid_Search`** concentra la **mayor tasa porcentual de falsos negativos (FNR)** en abandono alto (Clase 2): **17.06%** en XGBoost, **17.67%** en Red Neuronal y **19.40%** en Regresión Logística (seguido de `Organico` con 15.66% en XGB). Por su parte, **`Social_Ads`** tiene menor FNR porcentual (11.81% XGB) debido a que casi duplica la prevalencia real de abandono alto (**29.69%** frente a ~16.2% en los demás canales), concentrando el **mayor volumen absoluto de usuarios en riesgo no detectados (~340 en prueba)**; ambos canales ameritan reglas de retención diferenciadas (ajuste de umbral más agresivo en `Paid_Search` y retención proactiva temprana en `Social_Ads`).

---

### Caso C — Estabilidad de Red Eléctrica (`smart_grid_energy.db`)

| Modelo | Macro F1 | Accuracy | Tasa de Error | Recall C2 Global | Precisión C2 Global |
|---|---:|---:|---:|---:|---:|
| Regresión Logística (`max_iter=250`) | 0.7189 | 0.7945 | 20.55% | 49.66% | 76.41% |
| XGBoost (`n_estimators=900, lr=0.05`) | **0.7602** | 0.8248 | 17.52% | **57.79%** | 78.72% |
| Red Neuronal Backpropagation (`60 épocas`, óptimo ep. 59) | 0.7589 | **0.8250** | **17.50%** | 56.19% | **80.25%** |

- **C1 (Anticipación de Sobrecarga Crítica en Zonas Industriales con T > 30°C):** Sobre las 2,853 lecturas de prueba en zonas industriales (`Norte_Industrial` y `Bajio_Manufactura`) con `temperatura_c > 30°C` (825 eventos reales de Clase 2), la Red Neuronal logra **Recall (sensibilidad) = 59.64%**, **Precisión = 79.48%** y **F1 = 0.6814** (desglose: `Norte_Industrial` Recall 63.13% / Precisión 81.95%; `Bajio_Manufactura` Recall 55.38% / Precisión 76.30%), con **0 falsas alarmas críticas** desde Carga Nominal.
- **C2 (Dominancia Física en PCA):** Las 4 variables físicas presentan varianza casi equilibrada (~25% por eje), pero la separación entre **Carga Nominal (Clase 0)** y **Carga Elevada (Clase 1)** está dominada por dos combinaciones físicas claras:
  - **PC4** (mayor separación de centroides `|Δ| = 0.7350`): combinación sinérgica de **estrés térmico-eléctrico** (`temperatura_c = +0.700` y `corriente_a = +0.645` en fase).
  - **PC2** (`|Δ| = 0.6992`): eje de **potencia eléctrica efectiva** (`corriente_a = +0.621`, `voltaje_v = +0.537`, `factor_potencia = +0.514`).
- **C3 (Vulnerabilidad por Infraestructura `< 2005` vs `≥ 2005`):** Las subestaciones anteriores a 2005 **no presentan mayor tasa de error de clasificación** (Error NN: **17.11%** vs. **17.67%** en modernas, $\chi^2\ p=0.1239$) ni mayor frecuencia absoluta de eventos críticos ≥ P90 (**9.61%** vs. **10.17%**, $p=0.0487$). Sin embargo, debido a su menor capacidad instalada promedio (**71.72 MW** frente a **80.99 MW** en modernas), operan bajo un **mayor estrés relativo de utilización** (`consumo_kwh / capacidad_mw` = **2.46** vs. **2.33**, +5.6%).

---

## 7. Catálogo de Figuras Enumeradas

Todas las figuras se generan en `resultados/figuras/` a 180 DPI listas para su integración en el documento PDF institucional:

1. **Figura 1**: `resultados/figuras/figura_01_fraude_caracterizacion_interacciones.png` — Caracterización de fraude por horario, intentos de PIN e interacciones 3-way.
2. **Figura 2**: `resultados/figuras/figura_02_fraude_pr_auc_no_linealidad.png` — Curvas Precision-Recall comparativas e importancia de variables (A2).
3. **Figura 3**: `resultados/figuras/figura_03_fraude_umbral_operativo.png` — Optimización de umbral operativo Recall vs. FPR y comparativa 0.65 vs. 0.82 (A1).
4. **Figura 4**: `resultados/figuras/figura_04_fraude_ruido_epocas_nn.png` — Curva `train_loss` vs. `val_loss` y época exacta de divergencia por ruido de etiqueta (A3).
5. **Figura 5**: `resultados/figuras/figura_05_churn_deteccion_riesgo_medio.png` — Perfil Z-score y tamaño del efecto en transición a Riesgo Medio (B1).
6. **Figura 6**: `resultados/figuras/figura_06_churn_pca_degradacion_f1.png` — Varianza explicada PCA y degradación Macro F1 de LR vs. XGBoost en 5 PCs (B2).
7. **Figura 7**: `resultados/figuras/figura_07_churn_convergencia_modelos.png` — Convergencia de Red Neuronal (60 épocas) y desempeño global en abandono.
8. **Figura 8**: `resultados/figuras/figura_08_churn_fnr_por_canal.png` — Tasa y volumen de falsos negativos en abandono alto por canal de adquisición (B3).
9. **Figura 9**: `resultados/figuras/figura_09_grid_caracterizacion_zonas.png` — Demanda eléctrica por zona, umbral térmico >30°C y distribución de carga.
10. **Figura 10**: `resultados/figuras/figura_10_grid_pca_loadings_fisicos.png` — Matriz de *loadings* físicos y biplot PCA con centroides de régimen de carga (C2).
11. **Figura 11**: `resultados/figuras/figura_11_grid_sobrecarga_critica_nn.png` — Convergencia de Red Neuronal (60 épocas) y matriz de confusión en zonas industriales >30°C (C1).
12. **Figura 12**: `resultados/figuras/figura_12_grid_vulnerabilidad_infraestructura.png` — Comparativa de error y estrés crítico entre subestaciones `< 2005` y modernas (C3).
