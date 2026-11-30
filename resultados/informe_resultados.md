# Informe de Resultados Cuantitativos — Proyecto Parcial 2

**Docente:** M.C.C. Emmanuel Martínez Hernández  
**Tiempo total de ejecución:** 128.47 s

---

## Caso A: Detección de Fraude Financiero (`fintech_fraud.db`)

### Fase 1: ETL
- Transacciones brutas en BD: **4,284,000** → Únicas limpias: **4,200,000** (duplicados eliminados: **84,000**).
- Tasa de fraude global en BD: **6.124%**.
- Clientes: **502,500** → **500,000** | Comercios: **50,250** → **50,000**.
- Muestra estratificada de modelado: **344,000** transacciones.

### Fase 3: Métricas de Modelos y Respuestas Analíticas
| Modelo | PR-AUC | ROC-AUC | F1 (umbral 0.5) |
|---|---:|---:|---:|
| Regresión Logística (`max_iter=250`) | 0.193 | 0.7011 | 0.0446 |
| XGBoost (`n_estimators=900, lr=0.05`) | 0.2271 | 0.7272 | 0.0611 |
| Red Neuronal Backprop (`80 épocas`) | 0.2023 | 0.7073 | 0.068 |

- **A1 — Optimización de Umbral Operativo (XGBoost):**
  - ¿Cumple simultáneamente Recall ≥ 80% y FPR < 1.5%?: **False** (rango factible: `[]`).
  - Umbral óptimo recomendado: **t = 0.27** → Recall = **14.39%**, FPR = **1.37%**, Precision = **40.93%**.
  - Comparativa solicitada:
    - **t = 0.65**: Recall = **0.85%**, FPR = **0.01%**, Precision = **81.82%**.
    - **t = 0.82**: Recall = **0.00%**, FPR = **0.00%**, Precision = **0.00%**.
  - Mejor umbral con FPR < 1.5%: **t = 0.27** (Recall=14.39%, FPR=1.37%).
  - Mejor umbral con Recall ≥ 80%: **t = 0.03** (Recall=89.29%, FPR=71.57%).

- **A2 — No Linealidad del Riesgo:**
  - PR-AUC Regresión Logística: **0.193** → XGBoost: **0.2271** (**+0.0341**, +17.67%) | Red Neuronal: **0.2023** (**+0.0093**, +4.82%).

- **A3 — Resistencia al Ruido de Etiqueta (~1.5%):**
  - Óptimo de `val_loss`: **Época 15** (`val_loss`=0.21007, `train_loss`=0.20805).
  - Inicio exacto de divergencia/sobreajuste al ruido: **Época 16**.
  - Época final (80): `train_loss`=0.19471, `val_loss`=0.21809 (brecha = 0.02337).

---

## Caso B: Abandono de Clientes (`ecommerce_churn_ltv.db`)

### Fase 1: ETL
- Usuarios: **804,000** → **800,000** únicos (duplicados eliminados: **4,000**).
- Agregación sobre **3,060,000** sesiones web y **1,530,000** órdenes de compra.

### Fase 3: Métricas de Modelos y Respuestas Analíticas
| Modelo | Macro F1 (Completo) | Accuracy (Completo) | Macro F1 (PCA 5 PCs) | Degradación F1 |
|---|---:|---:|---:|---:|
| Regresión Logística (`max_iter=250`) | 0.846 | 0.8563 | 0.81 | −0.036 (−4.26%) |
| XGBoost (`n_estimators=900, lr=0.05`) | 0.8652 | 0.8735 | 0.8279 | −0.0373 (−4.31%) |
| Red Neuronal Backprop (`60 épocas`, óptimo ep. 19) | 0.8657 | 0.8745 | N/A | N/A |

- **B1 — Variables más discriminativas para Riesgo Medio (Clase 1):**
  - **calificacion_promedio**: Media C0=4.5687, C1=3.8405, C2=3.0042 (|d| 0vs1=1.3931, |d| 1vs2=1.4207, AUC 0vs1=0.8346, AUC 1vs2=0.8408)
  - **paginas_promedio**: Media C0=7.5014, C1=5.5075, C2=3.5306 (|d| 0vs1=1.2713, |d| 1vs2=1.5327, AUC 0vs1=0.8279, AUC 1vs2=0.8709)
  - **dias_envio_prom**: Media C0=2.3124, C1=4.0187, C2=5.7976 (|d| 0vs1=1.306, |d| 1vs2=1.0467, AUC 0vs1=0.8299, AUC 1vs2=0.7794)
  - **duracion_promedio_sesion**: Media C0=284.2435, C1=227.3845, C2=170.7289 (|d| 0vs1=0.5916, |d| 1vs2=0.6691, AUC 0vs1=0.6766, AUC 1vs2=0.6988)
  - **tasa_rebote**: Media C0=0.1798, C1=0.3404, C2=0.5013 (|d| 0vs1=0.627, |d| 1vs2=0.5569, AUC 0vs1=0.6738, AUC 1vs2=0.6595)

- **B2 — Impacto del Espacio Latente (PCA 5 componentes):**
  - Varianza explicada por primeros 5 PCs: **57.55%** (matriz completa) / **60.48%** (solo variables numéricas de comportamiento).
  - Degradación Macro F1: Regresión Logística cae **−0.036 (4.26%)** frente a XGBoost que cae **−0.0373 (4.31%)**.

- **B3 — Falsos Negativos en Abandono Alto (Clase 2) por Canal de Adquisición:**

| Canal | Usuarios Test | Clase 2 Real | Prevalencia C2 | FNR LR | FNR XGBoost | FNR NN |
|---|---:|---:|---:|---:|---:|---:|
| Social_Ads | 9,697 | 2,879 | 29.69% | 13.3% | 11.81% | 11.29% |
| Paid_Search | 10,001 | 1,624 | 16.24% | 19.4% | 17.06% | 17.67% |
| Organico | 9,874 | 1,648 | 16.69% | 18.33% | 15.66% | 15.05% |
| Email | 9,964 | 1,610 | 16.16% | 17.7% | 14.1% | 14.84% |
| Referido | 9,815 | 1,558 | 15.87% | 19.77% | 16.3% | 15.85% |
| Desconocido | 3,149 | 584 | 18.55% | 15.41% | 14.55% | 12.5% |

---

## Caso C: Estabilidad de Red Eléctrica (`smart_grid_energy.db`)

### Fase 1: ETL
- Lecturas brutas en BD: **4,590,000** → Únicas: **4,500,000** (duplicados eliminados: **90,000**).
- Registros de `voltaje_v` saneados con sufijo `' V'`: **6,680**.
- Umbrales de clase (`consumo_kwh`): Nominal `< 133.90 kWh (< P60)`, Elevada `[133.90, 182.24) kWh (P60-P90)`, Crítica `>= 182.24 kWh (>= P90)`.

### Fase 3: Métricas de Modelos y Respuestas Analíticas
| Modelo | Macro F1 | Accuracy | Tasa Error (%) | Recall C2 Global | Precision C2 Global |
|---|---:|---:|---:|---:|---:|
| Regresión Logística (`max_iter=250`) | 0.7189 | 0.7945 | 20.55% | 0.4966 | 0.7641 |
| XGBoost (`n_estimators=900, lr=0.05`) | 0.7602 | 0.8248 | 17.52% | 0.5779 | 0.7872 |
| Red Neuronal Backprop (`60 épocas`) | 0.7589 | 0.825 | 17.5% | 0.5619 | 0.8025 |

- **C1 — Anticipación de Sobrecarga Crítica (Red Neuronal, Zonas Industriales & T > 30°C):**
  - Lecturas evaluadas: **2,853** (eventos críticos reales: **825**).
  - **Recall (Sensibilidad) = 59.64%** | **Precisión = 79.48%** | **F1 = 0.6814**.

- **C2 — Dominancia Física en PCA:**
  - Varianza explicada: `{'PC1': 25.14, 'PC2': 25.08, 'PC3': 24.92, 'PC4': 24.86}`.
  - Componente principal dominante que separa Carga Nominal (0) vs. Carga Elevada (1): **PC4**.
  - Loadings: `{'PC1': {'voltaje_v': 0.4152, 'corriente_a': -0.4457, 'factor_potencia': 0.4356, 'temperatura_c': 0.6671}, 'PC2': {'voltaje_v': 0.5368, 'corriente_a': 0.6207, 'factor_potencia': 0.5144, 'temperatura_c': -0.2553}, 'PC3': {'voltaje_v': -0.7044, 'corriente_a': 0.0186, 'factor_potencia': 0.7072, 'temperatura_c': -0.0109}, 'PC4': {'voltaje_v': -0.2081, 'corriente_a': 0.6448, 'factor_potencia': -0.2135, 'temperatura_c': 0.6998}}`.

- **C3 — Vulnerabilidad por Infraestructura (`< 2005` vs `≥ 2005`):**
  - Antiguas (`< 2005`): Error NN = **17.111%**, Error XGB = **17.086%**, Frecuencia Crítica = **9.607%**, Ratio Consumo/Capacidad = **2.46**.
  - Modernas (`≥ 2005`): Error NN = **17.669%**, Error XGB = **17.705%**, Frecuencia Crítica = **10.172%**, Ratio Consumo/Capacidad = **2.3326**.
  - p-valor Chi² (Error NN): **0.12394** | p-valor Chi² (Frecuencia Crítica): **0.04867**.
