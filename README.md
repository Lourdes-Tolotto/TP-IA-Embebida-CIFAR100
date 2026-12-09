# TP de IA Embebida · Compresión en CIFAR-100

El objetivo es ajustar un clasificador de 100 clases a los límites de memoria y cómputo del ESP32-S3. Este avance conserva las corridas de la ResNet-56 de referencia y la CNN compacta entrenada sin destilación. La corrida con destilación y la evaluación oficial en test están pendientes.

## Resultados disponibles

| Métrica | ResNet-56 de referencia | CNN compacta |
|---|---:|---:|
| MACs | 125,75 M | 6,08 M |
| Pico de activaciones | 48,0 KB | 20,0 KB |
| Tamaño del archivo ESP-DL | — | 109,9 KB |
| Accuracy float en validación | — | 60,43 % |
| Accuracy INT8 en validación | — | 59,47 % |

La compacta reduce aproximadamente un 95 % los MACs y un 58 % el pico de activaciones. Parte de una convolución de 16 canales y usa un bloque separable para bajar temprano la resolución interna a 16 × 16. La cuantización restó 0,96 puntos porcentuales al medir ambos formatos sobre las mismas 4.488 imágenes de validación.

Las métricas de tamaño, memoria y cómputo de la compacta entran en Plata. El criterio de accuracy para ese nivel es 62 % en el test oficial. La próxima comparación es con la misma arquitectura entrenada por destilación usando la ResNet-56 como docente.

## Archivos de la compacta entrenada

- [compacta.onnx](salidas/compacta.onnx) es el modelo para correr el evaluador.
- [compacta.pth](salidas/compacta.pth) contiene el checkpoint de PyTorch.
- [compacta.log.json](salidas/compacta.log.json) registra la configuración y el historial de entrenamiento.
- [compacta_validacion.json](salidas/compacta_validacion.json) contiene las métricas de tamaño, cómputo y accuracy en validación.

Para evaluar el modelo ya entrenado, prepará el entorno con `IAE_1.ipynb` y copiá la carpeta `salidas/` de este repo a `IA_Embebida/evaluaciones/tp_cifar100/salidas/` en el clon de la cátedra. Después ejecutá las primeras dos celdas de código de `IAE_4.ipynb`. La destilación también usa el JSON de validación de la compacta como referencia.

## Notebooks

| Notebook | Qué contiene |
|---|---|
| [IAE_1.ipynb](IAE_1.ipynb) | Preparación del entorno y medición rápida de la ResNet-56. |
| [IAE_2-3.ipynb](IAE_2-3.ipynb) | Definición de la CNN compacta, medición rápida y entrenamiento de 200 épocas. |
| [IAE_4.ipynb](IAE_4.ipynb) | Medición INT8 y float en validación y celda para la evaluación oficial. |
| [IAE_Destilacion_Reproducible.ipynb](IAE_Destilacion_Reproducible.ipynb) | Entrenamiento con destilación y comparación en validación. Prepara sus propios entornos y guarda las versiones usadas. |
| [IAE_Compacta_Variante.ipynb](IAE_Compacta_Variante.ipynb) | Compacta v2 con destilación: un bloque más a 8 × 8 y 40 canales al final. Da 61,25 % INT8 en validación y 122,1 KB. |
| [IAE_Bronce.ipynb](IAE_Bronce.ipynb) | Nivel Bronce: tres arquitecturas candidatas, selección con 30 épocas, entrenamiento base, destilación y cuantización. Cada paso queda en `salidas/experimentos_bronce.json`, con una tabla y un gráfico de accuracy contra score. Corre en local o en Colab. |
| [IAE_Plata.ipynb](IAE_Plata.ipynb) | Nivel Plata: compacta v2 con destilación de 400 épocas y QAT. Registra cada paso en `salidas/experimentos_plata.json`. |
| [IAE_Oro.ipynb](IAE_Oro.ipynb) | Nivel Oro: arquitecturas separables en profundidad para ≤ 2 M MACs y ≤ 16 KB de pico, búsqueda de 30 épocas, 400 épocas con y sin destilación, y QAT. Registra cada paso en `salidas/experimentos_oro.json`. |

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
5. Elegí el modelo usando validación. Para la evaluación oficial, seleccioná su nombre en `IAE_4.ipynb` y activá `MODELO_ELEGIDO`. Esa celda evalúa en CPU con el test completo.

Los notebooks guardan los modelos, checkpoints y JSON de resultados en `IA_Embebida/evaluaciones/tp_cifar100/salidas/`. Las salidas de la primera corrida se pueden consultar en los notebooks y en la carpeta `salidas/` de este repo.

[Consigna de la cátedra](https://github.com/FIUBA-Posgrado-Inteligencia-Artificial/IA_Embebida/blob/b576e1820270877fabf495a3f7b81fb3b6e72a6a/evaluaciones/tp_cifar100/ENUNCIADO.md)
