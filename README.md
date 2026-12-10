# TP de IA Embebida · Compresión en CIFAR-100

El objetivo es ajustar un clasificador de 100 clases a los límites de memoria y cómputo del ESP32-S3. **Cumplimos los tres niveles (Bronce, Plata y Oro)** según `evaluar.py` de la cátedra, con accuracy int8 medida en las 10 000 imágenes de test.

## Modelos finales

| Nivel | Modelo | `.espdl` | Pico | MACs | INT8 test | Niveles que cumple | Score |
|---|---|---:|---:|---:|---:|---|---:|
| Bronce | [`bronce_b_kd_400ep_qat_lr0.0005`](salidas/bronce_b_kd_400ep_qat_lr0.0005.onnx) | 141,8 KB | 24,0 KB | 15,02 M | 65,09 % | Bronce | 0,1344 |
| Plata | [`plata_dws_c_kd_400ep_a0.5_qat_lr0.0005_30ep`](salidas/plata_dws_c_kd_400ep_a0.5_qat_lr0.0005_30ep.onnx) | 114,2 KB | 24,0 KB | 4,82 M | **67,33 %** | Bronce y Plata | **0,0794** |
| Oro | [`oro_a_kd_400ep_a0.5_qat_lr0.0005_20ep`](salidas/oro_a_kd_400ep_a0.5_qat_lr0.0005_20ep.onnx) | 61,4 KB | 16,0 KB | 1,86 M | 61,64 % | Oro | 0,0397 |

Los límites de cada nivel, según el enunciado:

| Nivel | `.espdl` | Pico | MACs | INT8 test |
|---|---:|---:|---:|---:|
| Bronce | ≤ 160 KB | ≤ 32 KB | ≤ 30 M | ≥ 63 % |
| Plata | ≤ 128 KB | ≤ 24 KB | ≤ 8 M | ≥ 62 % |
| Oro | ≤ 64 KB | ≤ 16 KB | ≤ 2 M | ≥ 52 % |

El ResNet-56 de referencia tiene 125,75 M MACs, 48 KB de pico y un `.espdl` de 949 KB (score 1).

El modelo de Plata también cumple Bronce, y con mejor accuracy y menor score que el de Bronce. Por eso es el que **compite** (score 0,0794). El de Oro no compite porque no llega al 63 % de Bronce. Cada modelo tiene en `salidas/` su `.onnx`, su `.espdl`, el checkpoint `.pth`, el log de entrenamiento y el JSON de la evaluación oficial (`*_oficial.json`).

**Entrega:** la carpeta [modelos_finales/](modelos_finales/README.md) tiene el mejor modelo de cada nivel como `bronce.onnx`, `plata.onnx` y `oro.onnx`, con su `.espdl`, checkpoint, log, resultado oficial y un README con las características de cada uno. Como el modelo de Plata también es el mejor en Bronce, `bronce.onnx` es ese mismo modelo; `bronce_b` queda en `salidas/` como el primer modelo que cumplió Bronce. La carpeta se regenera con [actualizar_modelos_finales.py](actualizar_modelos_finales.py) cada vez que hay una evaluación oficial nueva.

### Arquitecturas

Todas usan los bloques de `modelos.py` de la cátedra.

| Modelo | Arquitectura | Parámetros |
|---|---|---:|
| Bronce (`bronce_b`) | stem de 16 a 32 × 32; un bloque separable que baja a 16 × 16 con 32 canales; 2 bloques residuales de 32; 2 de 48 a 8 × 8 | 120 852 |
| Plata (`plata_dws_c`) | stem de 16 a 32 × 32; sólo bloques separables: 48 × 3 a 16 × 16, 112 × 3 a 8 × 8 y 144 × 2 a 4 × 4 | 94 820 |
| Oro (`oro_a`) | stem de 12 a 32 × 32; sólo bloques separables: 32 × 2 a 16 × 16, 64 × 3 a 8 × 8 y 104 × 2 a 4 × 4 | 44 140 |

### Receta

Los tres modelos siguen los mismos pasos:

1. **Búsqueda de baja fidelidad:** entrenar varias arquitecturas candidatas 30 épocas y quedarse con la mejor en validación.
2. **Destilación de 400 épocas** desde la ResNet-56 (T = 4). En Bronce, α = 0,9; en Plata y Oro, α = 0,5.
3. **QAT que imita a esp-ppq** ([qat_espdl.py](qat_espdl.py)): BN plegada, escalas en potencia de 2 y la mejor época según la int8 en validación. Lleva la caída float → int8 a ~0.
4. **Nombres cortos en el ONNX** (Plata y Oro): ahorran ~5 KB de `.espdl` sin cambiar pesos ni operaciones. Es una optimización del formato, no del modelo.

La validación usa las imágenes de val que no se usan para calibrar (4488). La evaluación en test se hizo una sola vez por modelo, después de elegirlo.

## Qué funcionó y qué no

| Paso | Resultado |
|---|---|
| QAT que imita a esp-ppq | La pérdida por cuantización pasó de 1 a 3 pp a ~0 en los tres niveles. En Bronce sumó 1,4 pp en int8. |
| Destilación con α = 0,5 en modelos chicos | En Oro sumó 2,7 pp en float respecto de no destilar. En la compacta v2, bajar α de 0,9 a 0,7 ya había sumado 1 pp: con modelos chicos conviene más peso en las etiquetas, como avisa el enunciado. |
| Bloques separables en profundidad en lugar de residuales densos | **El cambio que más rindió.** En Plata, la compacta v2 (residual) llegó a 61,59 % en test y no alcanzó. La familia separable dio 67,33 % con menos pesos y un 33 % menos de MACs. |
| Menos capas y más anchas (compacta v2) | No mejoró. A 8 × 8, la profundidad rindió más que el ancho. |
| Combinar α = 0,7 con etapa final más ancha (compacta v2) | Las mejoras no se sumaron (62,70 % en validación). |
| ReLU6 y CLE (igualación entre capas) para la cuantización | En Bronce, ReLU6 sumó 0,5 pp en int8 y CLE restó 0,4 pp. El QAT sumó 1,4 pp y los reemplazó. |
| 400 épocas sin destilación | No sumaron en float (Bronce). Con destilación sí: +0,4 pp. |

La validación sobreestimó el test entre 0,6 y 2,5 pp, más cuanto más elegimos con ella. Por eso pedimos margen en validación antes de gastar una evaluación en test.

Los registros completos, con una fila por experimento, están en `salidas/experimentos_bronce.json`, `experimentos_plata.json` y `experimentos_oro.json`, junto con sus gráficos de accuracy contra score (`.png`).

## Notebooks

| Notebook | Qué contiene |
|---|---|
| [IAE_1.ipynb](IAE_1.ipynb) | Preparación del entorno y medición rápida de la ResNet-56. |
| [IAE_2-3.ipynb](IAE_2-3.ipynb) | Definición de la CNN compacta, medición rápida y entrenamiento de 200 épocas. |
| [IAE_4.ipynb](IAE_4.ipynb) | Medición INT8 y float en validación y celda para la evaluación oficial. |
| [IAE_Destilacion_Reproducible.ipynb](IAE_Destilacion_Reproducible.ipynb) | Entrenamiento con destilación y comparación en validación. Prepara sus propios entornos y guarda las versiones usadas. |
| [IAE_Compacta_Variante.ipynb](IAE_Compacta_Variante.ipynb) | Compacta v2 con destilación: un bloque más a 8 × 8 y 40 canales al final. Da 61,25 % INT8 en validación y 122,1 KB. |
| [IAE_Bronce.ipynb](IAE_Bronce.ipynb) | Nivel Bronce: tres arquitecturas candidatas, selección con 30 épocas, entrenamiento base, destilación y cuantización. Cada paso queda en `salidas/experimentos_bronce.json`, con una tabla y un gráfico de accuracy contra score. Corre en local o en Colab. |
| [IAE_Plata.ipynb](IAE_Plata.ipynb) | Nivel Plata: primero la compacta v2 con destilación de 400 épocas, QAT y nombres cortos (61,59 % en test, no alcanzó); después, la familia separable de Oro escalada al presupuesto de Plata (67,33 % en test). Registra cada paso en `salidas/experimentos_plata.json`. |
| [IAE_Oro.ipynb](IAE_Oro.ipynb) | Nivel Oro: arquitecturas separables en profundidad para ≤ 2 M MACs y ≤ 16 KB de pico, búsqueda de 30 épocas, 400 épocas con y sin destilación, y QAT (61,64 % en test). Registra cada paso en `salidas/experimentos_oro.json`. |

[utilidades_tp.py](utilidades_tp.py) reúne la preparación del entorno, el entrenamiento, la medición en validación y el registro de experimentos. Lo usan los notebooks nuevos. Busca la carpeta de la cátedra en `tp_cifar100/` o en `IA_Embebida/evaluaciones/tp_cifar100/`.

## Cómo reproducir

Se necesitan Git, uv y un kernel de Python para abrir los notebooks en VS Code. Desde esta carpeta, cloná el repo de la cátedra y usá la revisión indicada.

```bash
git clone https://github.com/FIUBA-Posgrado-Inteligencia-Artificial/IA_Embebida.git IA_Embebida
git -C IA_Embebida checkout b576e1820270877fabf495a3f7b81fb3b6e72a6a
```

1. Abrí esta carpeta en VS Code. Si ya tenés el código de la cátedra en otra ubicación, indicá en `RUTA_TP` la carpeta que contiene `evaluar.py`.
2. Ejecutá `IAE_1.ipynb` para preparar el entorno y luego `IAE_2-3.ipynb` para generar `compacta.onnx`.
3. Ejecutá las primeras dos celdas de código de `IAE_4.ipynb` para calibrar con 512 imágenes y evaluar con las 4.488 restantes de validación.
4. Para reproducir la destilación, ejecutá `IAE_Destilacion_Reproducible.ipynb`. Su configuración inicial usa una GPU NVIDIA compatible con CUDA 12.1. Con `USAR_GPU = False` entrena en CPU.
5. Los modelos finales salen de `IAE_Bronce.ipynb`, `IAE_Plata.ipynb` (sección 9) e `IAE_Oro.ipynb`, que corren en local o en Colab y reutilizan lo que ya está en `salidas/`. Las corridas largas conviene hacerlas en Colab con GPU.
6. Elegí el modelo usando validación. Para la evaluación oficial, seleccioná su nombre en `IAE_4.ipynb` y activá `MODELO_ELEGIDO`. Esa celda evalúa en CPU con el test completo.

Los notebooks guardan los modelos, checkpoints y JSON de resultados en `IA_Embebida/evaluaciones/tp_cifar100/salidas/`. Las salidas de la primera corrida se pueden consultar en los notebooks y en la carpeta `salidas/` de este repo.

[Consigna de la cátedra](https://github.com/FIUBA-Posgrado-Inteligencia-Artificial/IA_Embebida/blob/b576e1820270877fabf495a3f7b81fb3b6e72a6a/evaluaciones/tp_cifar100/ENUNCIADO.md)
