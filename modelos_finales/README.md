# Modelos finales

El mejor modelo de cada nivel, elegido entre los evaluados oficialmente en test (`salidas/*_oficial.json`): el de mayor accuracy int8 entre los que cumplen el nivel según `evaluar.py`. **Este archivo lo genera [`actualizar_modelos_finales.py`](../actualizar_modelos_finales.py); no lo edites a mano.**

| Nivel | Archivo | `.espdl` | Pico | MACs | INT8 test | Float test | Cumple | Score |
|---|---|---:|---:|---:|---:|---:|---|---:|
| Bronce | [`bronce.onnx`](bronce.onnx) | 114,2 KB | 24,0 KB | 4,82 M | **67,33 %** | 67,30 % | Bronce, Plata | 0,0794 |
| Plata | [`plata.onnx`](plata.onnx) | 114,2 KB | 24,0 KB | 4,82 M | **67,33 %** | 67,30 % | Bronce, Plata | 0,0794 |
| Oro | [`oro.onnx`](oro.onnx) | 61,4 KB | 16,0 KB | 1,86 M | **61,64 %** | 61,77 % | Oro | 0,0397 |

Límites del enunciado:

| Nivel | `.espdl` | Pico | MACs | INT8 test |
|---|---:|---:|---:|---:|
| Bronce | ≤ 160 KB | ≤ 32 KB | ≤ 30 M | ≥ 63 % |
| Plata | ≤ 128 KB | ≤ 24 KB | ≤ 8 M | ≥ 62 % |
| Oro | ≤ 64 KB | ≤ 16 KB | ≤ 2 M | ≥ 52 % |

**Competencia:** participa el de menor score entre los que cumplen Bronce: `plata_dws_c_kd_400ep_a0.5_qat_lr0.0005_30ep`, con score 0,0794.

Bronce y Plata son el mismo modelo (`plata_dws_c_kd_400ep_a0.5_qat_lr0.0005_30ep`): cumple los dos niveles y es el mejor en ambos. Sus archivos están repetidos para que cada nivel quede completo.

Archivos de cada nivel:

- `<nivel>.onnx`: el modelo que se entrega y que evalúa `evaluar.py`.
- `<nivel>.espdl`: el modelo cuantizado a int8 por esp-ppq (lo que va a la flash).
- `<nivel>.pth`: checkpoint de PyTorch (`cfg` de `modelos.py` y `state_dict`, con la BN plegada si pasó por QAT).
- `<nivel>.log.json`: el log del último paso de entrenamiento.
- `<nivel>_oficial.json`: el resultado de `evaluar.py` en test.
- `modelos_finales.json`: este resumen en formato JSON.

## Bronce y Plata: `plata_dws_c_kd_400ep_a0.5_qat_lr0.0005_30ep`

**Arquitectura:** stem conv 3 × 3 de 16 canales a 32 × 32; 3 × `dws` de 48 a 16 × 16; 3 × `dws` de 112 a 8 × 8; 2 × `dws` de 144 a 4 × 4; pooling global y `Linear` de 100.

```python
{'stem': (16, 1), 'stages': [('dws', 48, 1, 2, 1), ('dws', 48, 2, 1, 1), ('dws', 112, 1, 2, 1), ('dws', 112, 2, 1, 1), ('dws', 144, 1, 2, 1), ('dws', 144, 1, 1, 1)]}
```

- Parámetros: 94.820
- `.espdl`: 116.992 bytes (114,2 KB)
- Pico de activaciones: 24,0 KB
- MACs: 4.824.128
- Accuracy en test: 67,33 % int8, 67,30 % float

**Cómo se obtuvo:**

1. Destilación de 400 épocas desde la ResNet-56 (T = 4, α = 0,5).
2. QAT que imita a esp-ppq: 30 épocas, lr 0.0005, mejor época 27 según la int8 en validación.
3. Nombres cortos en el ONNX (ahorra ~5 KB de `.espdl`; no cambia pesos ni operaciones).

Notebook: [IAE_Plata.ipynb](../IAE_Plata.ipynb).

## Oro: `oro_a_kd_400ep_a0.5_qat_lr0.0005_20ep`

**Arquitectura:** stem conv 3 × 3 de 12 canales a 32 × 32; 2 × `dws` de 32 a 16 × 16; 3 × `dws` de 64 a 8 × 8; 2 × `dws` de 104 a 4 × 4; pooling global y `Linear` de 100.

```python
{'stem': (12, 1), 'stages': [('dws', 32, 1, 2, 1), ('dws', 32, 1, 1, 1), ('dws', 64, 1, 2, 1), ('dws', 64, 2, 1, 1), ('dws', 104, 1, 2, 1), ('dws', 104, 1, 1, 1)]}
```

- Parámetros: 44.140
- `.espdl`: 62.896 bytes (61,4 KB)
- Pico de activaciones: 16,0 KB
- MACs: 1.855.264
- Accuracy en test: 61,64 % int8, 61,77 % float

**Cómo se obtuvo:**

1. Destilación de 400 épocas desde la ResNet-56 (T = 4, α = 0,5).
2. QAT que imita a esp-ppq: 20 épocas, lr 0.0005, mejor época 20 según la int8 en validación.
3. Nombres cortos en el ONNX (ahorra ~5 KB de `.espdl`; no cambia pesos ni operaciones).

Notebook: [IAE_Oro.ipynb](../IAE_Oro.ipynb).

## Cómo actualizar

1. Elegí el modelo nuevo con la validación y evaluálo oficialmente (`tp.evaluar_oficial`, última sección de cada notebook). Deja `salidas/<modelo>_oficial.json` y el `.espdl`.
2. Desde la raíz del repo, corré `python actualizar_modelos_finales.py`. Si el modelo nuevo es mejor en algún nivel, reemplaza sus archivos y este README.
