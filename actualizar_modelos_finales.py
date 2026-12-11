"""Arma la carpeta modelos_finales/ con los modelos fijados para la entrega.

Uso (desde la raíz del repo):

    python actualizar_modelos_finales.py

Copia los archivos de los modelos declarados en MODELOS_FINALES y regenera
modelos_finales/README.md. Los resultados oficiales se usan para verificar los
niveles declarados y documentar sus métricas, no para elegir modelos.
Sólo usa la biblioteca estándar.
"""

from __future__ import annotations

import ast
import json
import shutil
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
SALIDAS = RAIZ / "salidas"
DESTINO = RAIZ / "modelos_finales"

NIVELES = {  # nivel: (pesos_max, pico_max, macs_max, acc_min), como en ENUNCIADO.md
    "Bronce": (163_840, 32_768, 30_000_000, 0.63),
    "Plata": (131_072, 24_576, 8_000_000, 0.62),
    "Oro": (65_536, 16_384, 2_000_000, 0.52),
}
MODELO_BRONCE_PLATA = "plata_dws_c_kd_400ep_a0.5_qat_lr0.0005_30ep"
MODELO_ORO = "oro_a_kd_400ep_a0.5_qat_lr0.0005_20ep"
MODELOS_FINALES = {
    "Bronce": MODELO_BRONCE_PLATA,
    "Plata": MODELO_BRONCE_PLATA,
    "Oro": MODELO_ORO,
}
SUFIJOS = (".onnx", ".espdl", ".pth", ".log.json")


def kb(b):
    return f"{b / 1024:.1f} KB".replace(".", ",")


def pct(x):
    return f"{100 * x:.2f} %".replace(".", ",")


def num(x, dec=4):
    return f"{x:.{dec}f}".replace(".", ",")


def miles(n):
    return f"{n:,}".replace(",", ".")


def leer(ruta: Path):
    return json.loads(ruta.read_text(encoding="utf-8"))


def registros() -> dict[str, tuple[str, dict]]:
    """experimento -> (notebook, fila) de todos los registros salidas/experimentos_*.json."""
    filas = {}
    for reg in sorted(SALIDAS.glob("experimentos_*.json")):
        notebook = f"IAE_{reg.stem.split('_', 1)[1].capitalize()}.ipynb"
        for fila in leer(reg):
            filas[fila["experimento"]] = (notebook, fila)
    return filas


def arquitectura(cfg: dict) -> str:
    """Describe la cfg de modelos.py con la resolución de cada tramo."""
    canales, stride = cfg["stem"]
    res = 32 // stride
    partes = [f"stem conv 3 × 3 de {canales} canales a {res} × {res}"]
    tramos = []  # [tipo, canales, n, res]
    for tipo, cout, n, s, _ in cfg["stages"]:
        for i in range(n):
            if i == 0:
                res //= s
            if tramos and tramos[-1][0] == tipo and tramos[-1][1] == cout and tramos[-1][3] == res:
                tramos[-1][2] += 1
            else:
                tramos.append([tipo, cout, 1, res])
    for tipo, cout, n, r in tramos:
        partes.append(f"{n} × `{tipo}` de {cout} a {r} × {r}")
    if cfg.get("head"):
        partes.append(f"conv 1 × 1 de {cfg['head']}")
    if cfg.get("act"):
        partes.append(f"activación {cfg['act']}")
    return "; ".join(partes) + "; pooling global y `Linear` de 100"


def receta(nombre: str, filas) -> list[str]:
    """Reconstruye los pasos de entrenamiento siguiendo los logs (QAT -> base)."""
    pasos = []
    actual = nombre
    for _ in range(5):
        log_ruta = SALIDAS / f"{actual}.log.json"
        if not log_ruta.is_file():
            pasos.append(f"`{actual}` (sin log en salidas/)")
            break
        log = leer(log_ruta)
        args = log.get("args", {})
        if "QAT" in log.get("tecnica", ""):
            pasos.append(f"QAT que imita a esp-ppq: {args.get('epocas')} épocas, lr {float(args.get('lr')):g}, "
                         f"mejor época {log.get('mejor_epoca')} según la int8 en validación")
            actual = Path(args["base"].replace("\\", "/")).stem
            continue
        if args.get("teacher") not in (None, "None"):
            pasos.append(f"destilación de {args.get('epocas')} épocas desde la ResNet-56 "
                         f"(T = {num(float(args.get('T')), 1).rstrip('0').rstrip(',')}, "
                         f"α = {num(float(args.get('alpha')), 2).rstrip('0').rstrip(',')})")
        else:
            pasos.append(f"entrenamiento de {args.get('epocas')} épocas sin destilación")
        break
    pasos.reverse()  # del primer entrenamiento al último paso
    if "nombres cortos" in filas.get(nombre, ("", {}))[1].get("tecnica", ""):
        pasos.append("nombres cortos en el ONNX (ahorra ~5 KB de `.espdl`; no cambia pesos ni operaciones)")
    return pasos


def cfg_de(nombre: str, filas) -> dict | None:
    fila = filas.get(nombre, ("", {}))[1]
    if fila.get("cfg"):
        return ast.literal_eval(fila["cfg"])
    return None


def cargar_modelos_finales() -> dict[str, dict]:
    """Carga y verifica sólo los modelos declarados, antes de copiar archivos."""
    oficiales = {}
    for nombre in dict.fromkeys(MODELOS_FINALES.values()):
        ruta = SALIDAS / f"{nombre}_oficial.json"
        archivos = [ruta, *(SALIDAS / f"{nombre}{suf}" for suf in SUFIJOS)]
        faltantes = [p.name for p in archivos if not p.is_file()]
        if faltantes:
            raise SystemExit(f"Faltan archivos en salidas/ para {nombre}: {', '.join(faltantes)}.")
        resultado = leer(ruta)
        if resultado.get("modelo") != f"{nombre}.onnx":
            raise SystemExit(f"{ruta.name} no corresponde al modelo {nombre}.onnx.")
        oficiales[nombre] = {**resultado, "nombre": nombre}

    finales = {}
    for nivel, nombre in MODELOS_FINALES.items():
        resultado = oficiales[nombre]
        if nivel not in (resultado.get("niveles") or []):
            raise SystemExit(f"El evaluador oficial no acredita {nivel} para {nombre}.")
        finales[nivel] = resultado
    return finales


def main():
    finales = cargar_modelos_finales()
    filas = registros()
    DESTINO.mkdir(exist_ok=True)
    resumen = {}
    for nivel, r in finales.items():
        base = nivel.lower()
        for suf in SUFIJOS:
            origen = SALIDAS / f"{r['nombre']}{suf}"
            shutil.copy2(origen, DESTINO / f"{base}{suf}")
        shutil.copy2(SALIDAS / f"{r['nombre']}_oficial.json", DESTINO / f"{base}_oficial.json")
        resumen[nivel] = {
            "modelo": r["nombre"],
            "notebook": filas.get(r["nombre"], ("", {}))[0],
            "cfg": repr(cfg_de(r["nombre"], filas)),
            "receta": receta(r["nombre"], filas),
            **{k: r[k] for k in ("parametros", "macs", "pico_activaciones_bytes", "pesos_bytes",
                                 "acc_float", "acc_int8", "niveles", "compite", "score")},
        }
    (DESTINO / "modelos_finales.json").write_text(
        json.dumps(resumen, indent=2, ensure_ascii=False), encoding="utf-8")
    (DESTINO / "README.md").write_text(readme(resumen), encoding="utf-8")
    for nivel, m in resumen.items():
        print(f"{nivel:<7} {m['modelo']}  int8 test {pct(m['acc_int8'])}  score {m['score']:.4f}")


def readme(resumen: dict) -> str:
    l = ["# Modelos finales", "",
         "El script empaqueta los modelos declarados en `MODELOS_FINALES`. "
         "Los resultados oficiales en test se usan para reportar las métricas y verificar "
         "qué niveles cumplen esos modelos. **Este archivo lo genera "
         "[`actualizar_modelos_finales.py`](../actualizar_modelos_finales.py); no lo edites a mano.**", "",
         "| Nivel | Archivo | `.espdl` | Pico | MACs | INT8 test | Float test | Cumple | Score |",
         "|---|---|---:|---:|---:|---:|---:|---|---:|"]
    for nivel, m in resumen.items():
        l.append(f"| {nivel} | [`{nivel.lower()}.onnx`]({nivel.lower()}.onnx) | {kb(m['pesos_bytes'])} | "
                 f"{kb(m['pico_activaciones_bytes'])} | {num(m['macs'] / 1e6, 2)} M | "
                 f"**{pct(m['acc_int8'])}** | {pct(m['acc_float'])} | {', '.join(m['niveles'])} | "
                 f"{num(m['score'])} |")
    l += ["", "Límites del enunciado:", "",
          "| Nivel | `.espdl` | Pico | MACs | INT8 test |", "|---|---:|---:|---:|---:|"]
    for nivel, (p, a, mac, acc) in NIVELES.items():
        l.append(f"| {nivel} | ≤ {p // 1024} KB | ≤ {a // 1024} KB | ≤ {mac // 1_000_000} M | ≥ {round(100 * acc)} % |")

    compiten = {m["modelo"]: m for m in resumen.values() if m["compite"]}
    if compiten:
        mejor = min(compiten.values(), key=lambda m: m["score"])
        l += ["", f"**Competencia:** participa el de menor score entre los que cumplen Bronce: "
                  f"`{mejor['modelo']}`, con score {num(mejor['score'])}."]
    repetidos = {}
    for nivel, m in resumen.items():
        repetidos.setdefault(m["modelo"], []).append(nivel)
    for modelo, niveles in repetidos.items():
        if len(niveles) > 1:
            l += ["", f"{' y '.join(niveles)} son el mismo modelo (`{modelo}`): cumple los dos niveles. "
                      f"Sus archivos se copian con los dos nombres para mantener la estructura de la entrega."]

    l += ["", "Archivos de cada nivel:", "",
          "- `<nivel>.onnx`: el modelo que se entrega y que evalúa `evaluar.py`.",
          "- `<nivel>.espdl`: el modelo cuantizado a int8 por esp-ppq (lo que va a la flash).",
          "- `<nivel>.pth`: checkpoint de PyTorch (`cfg` de `modelos.py` y `state_dict`, con la BN plegada si pasó por QAT).",
          "- `<nivel>.log.json`: el log del último paso de entrenamiento.",
          "- `<nivel>_oficial.json`: el resultado de `evaluar.py` en test.",
          "- `modelos_finales.json`: este resumen en formato JSON."]

    vistos = set()
    for nivel, m in resumen.items():
        if m["modelo"] in vistos:
            continue
        vistos.add(m["modelo"])
        l += ["", f"## {' y '.join(repetidos[m['modelo']])}: `{m['modelo']}`", ""]
        cfg = ast.literal_eval(m["cfg"]) if m["cfg"] != "None" else None
        if cfg:
            l += [f"**Arquitectura:** {arquitectura(cfg)}.", "",
                  f"```python\n{m['cfg']}\n```", ""]
        l += [f"- Parámetros: {miles(m['parametros'])}",
              f"- `.espdl`: {miles(m['pesos_bytes'])} bytes ({kb(m['pesos_bytes'])})",
              f"- Pico de activaciones: {kb(m['pico_activaciones_bytes'])}",
              f"- MACs: {miles(m['macs'])}",
              f"- Accuracy en test: {pct(m['acc_int8'])} int8, {pct(m['acc_float'])} float",
              "", "**Cómo se obtuvo:**", ""]
        l += [f"{i}. {p[0].upper() + p[1:]}." for i, p in enumerate(m["receta"], 1)]
        if m["notebook"]:
            l += ["", f"Notebook: [{m['notebook']}](../{m['notebook']})."]

    l += ["", "## Cómo actualizar", "",
          "1. Si cambia un modelo, fijá su export a partir de la validación y actualizá "
          "`MODELOS_FINALES` en el script.",
          "2. Dejá sus artefactos y el resultado del evaluador oficial en `salidas/`.",
          "3. Desde la raíz del repo, corré `python actualizar_modelos_finales.py`. "
          "El script verifica los niveles declarados y regenera el paquete.", ""]
    return "\n".join(l)


if __name__ == "__main__":
    main()
