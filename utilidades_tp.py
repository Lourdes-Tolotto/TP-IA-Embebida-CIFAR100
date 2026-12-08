"""
Utilidades compartidas por los notebooks del TP de CIFAR-100.

Centraliza lo que antes se repetía en cada notebook:
  - ubicar la carpeta de la cátedra (la que contiene evaluar.py),
  - preparar el entorno del TP con uv (el mismo que usa el evaluador),
  - exportar, medir, entrenar y evaluar en validación,
  - llevar un registro de experimentos (una fila por técnica aplicada)
    para armar la tabla comparativa y la frontera de Pareto del informe.

Todo se ejecuta en el entorno de uv en un proceso aparte, así el kernel del
notebook no necesita torch ni esp-ppq. Funciona igual en Windows (CPU) y en
Colab (Linux con GPU: el torch de PyPI para Linux ya trae CUDA).
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parent
COMMIT_CATEDRA = "b576e1820270877fabf495a3f7b81fb3b6e72a6a"
URL_CATEDRA = "https://github.com/FIUBA-Posgrado-Inteligencia-Artificial/IA_Embebida.git"
SUBCARPETA = Path("evaluaciones") / "tp_cifar100"

# Valores de referencia del baseline (reglas.json) para el score.
BASE_BYTES = 971_760
BASE_MACS = 125_753_600

EN_COLAB = "google.colab" in sys.modules or Path("/content").is_dir()
WINDOWS = os.name == "nt"


# ---------------------------------------------------------------------------
# Entorno
# ---------------------------------------------------------------------------

def localizar_tp(ruta=None) -> Path:
    """Devuelve la carpeta de la cátedra que contiene evaluar.py."""
    if ruta is not None:
        opciones = [Path(ruta)]
    else:
        bases = [Path.cwd(), REPO]
        opciones = []
        for base in bases:
            opciones += [base, base / "tp_cifar100", base / "IA_Embebida" / SUBCARPETA]
    for opcion in opciones:
        if (opcion / "evaluar.py").is_file():
            return opcion.resolve()
    raise FileNotFoundError(
        "No se encontró evaluar.py. Cloná el repo de la cátedra en IA_Embebida/ "
        "(ver README) o indicá la ruta en RUTA_TP.")


def clonar_catedra(destino: Path = REPO / "IA_Embebida") -> Path:
    """Clona el repo de la cátedra en la revisión usada por el grupo (útil en Colab)."""
    if not (destino / SUBCARPETA / "evaluar.py").is_file():
        subprocess.run(["git", "clone", "-q", URL_CATEDRA, str(destino)], check=True)
        subprocess.run(["git", "-C", str(destino), "checkout", "-q", COMMIT_CATEDRA], check=True)
    return (destino / SUBCARPETA).resolve()


def _buscar_uv() -> str:
    uv = shutil.which("uv")
    if uv is None and WINDOWS:
        winget = Path(os.environ["LOCALAPPDATA"]) / "Microsoft" / "WinGet" / "Packages"
        uv = next((str(p) for p in winget.glob("astral-sh.uv*/uv.exe")), None)
    if uv is None and EN_COLAB:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "uv"], check=True)
        uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("No se encontró uv. En Windows: winget install --id=astral-sh.uv -e")
    return uv


# Envuelve modelos.construir para respetar cfg["act"] ("relu" por defecto o "relu6").
# modelos.py de la cátedra no tiene esa opción; se inyecta sin modificar sus archivos.
_CONSTRUIR_CON_ACT = (
    "import torch.nn as nn\n"
    "_construir_orig = modelos.construir\n"
    "def _a_relu6(modulo):\n"
    "    for nombre, hijo in modulo.named_children():\n"
    "        if isinstance(hijo, nn.ReLU):\n"
    "            setattr(modulo, nombre, nn.ReLU6(inplace=True))\n"
    "        else:\n"
    "            _a_relu6(hijo)\n"
    "def _construir(nombre_o_cfg, *a, **k):\n"
    "    red = _construir_orig(nombre_o_cfg, *a, **k)\n"
    "    cfg = modelos.CONFIGS[nombre_o_cfg] if isinstance(nombre_o_cfg, str) else nombre_o_cfg\n"
    "    if cfg.get('act', 'relu') == 'relu6':\n"
    "        _a_relu6(red)\n"
    "    return red\n"
    "modelos.construir = _construir\n"
)


class TP:
    """Acceso al TP: correr scripts en el entorno de uv y guardar resultados."""

    def __init__(self, ruta_tp=None, salidas=None, registro="experimentos.json"):
        self.carpeta = localizar_tp(ruta_tp)
        self.uv = _buscar_uv()
        base = Path(os.environ["LOCALAPPDATA"]) if WINDOWS else Path.home() / ".cache"
        self.venv = base / "ia-embebida-cifar100-venv"
        self.env = dict(os.environ, PYTHONUTF8="1", PYTHONHASHSEED="0",
                        UV_PROJECT_ENVIRONMENT=str(self.venv), NO_COLOR="1")
        self.salidas = Path(salidas) if salidas else self.carpeta / "salidas"
        self.salidas.mkdir(parents=True, exist_ok=True)
        # Un nombre suelto va a salidas/ del repo (versionado); una ruta se usa tal cual
        # (en Colab conviene ponerlo junto a las salidas en Drive).
        registro = Path(registro)
        self.registro = registro if registro.parent != Path(".") else REPO / "salidas" / registro
        print(f"Carpeta del TP: {self.carpeta}")
        print(f"Salidas:        {self.salidas}")
        print(f"Registro:       {self.registro}")

    # -- ejecución -----------------------------------------------------------
    def preparar(self, python="3.11"):
        """uv sync con el lock de la cátedra.

        `python` puede ser una versión ("3.11", uv la descarga si falta) o la ruta
        a un intérprete 3.10/3.11 ya instalado. Si el entorno ya existe, se reutiliza.
        """
        comando = [self.uv, "sync", "--locked"]
        if not (self.venv / ("Scripts/python.exe" if WINDOWS else "bin/python")).is_file():
            comando += ["--python", python]
        self._correr(comando)
        info = self.python("-c", "import torch; print('torch', torch.__version__, "
                           "'| CUDA:', torch.cuda.is_available())", capturar=True)
        print(info)
        self.cuda = "CUDA: True" in info

    def _correr(self, comando, capturar=False, env=None):
        comando = list(map(str, comando))
        env = env or self.env
        if capturar:
            return subprocess.check_output(comando, cwd=self.carpeta, env=env,
                                           encoding="utf-8", errors="replace").strip()
        with subprocess.Popen(comando, cwd=self.carpeta, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, encoding="utf-8",
                              errors="replace") as proceso:
            try:
                for linea in proceso.stdout:
                    print(linea, end="", flush=True)
                codigo = proceso.wait()
            except KeyboardInterrupt:
                proceso.terminate()
                raise
        if codigo != 0:
            raise subprocess.CalledProcessError(codigo, comando)

    def python(self, *argumentos, capturar=False, env=None):
        return self._correr([self.uv, "run", "--locked", "python", "-u", *argumentos],
                            capturar=capturar, env=env)

    # -- arquitectura --------------------------------------------------------
    def medir_arquitectura(self, nombre: str, cfg: dict) -> dict:
        """Exporta la red con pesos iniciales y mide MACs, pico y parámetros (--rapido)."""
        onnx_ini = self.salidas / f"{nombre}_sin_entrenar.onnx"
        codigo = ("import ast, sys, torch\n"
                  "from modelos import construir, exportar_onnx\n"
                  "torch.manual_seed(0)\n"
                  "exportar_onnx(construir(ast.literal_eval(sys.argv[1])), sys.argv[2])\n")
        self.python("-c", codigo, repr(cfg), onnx_ini)
        return self.medir_rapido(onnx_ini)

    def medir_rapido(self, onnx) -> dict:
        destino = self.salidas / f"{Path(onnx).stem}_rapido.json"
        self.python("evaluar.py", onnx, "--rapido", "--json", destino)
        return json.loads(destino.read_text(encoding="utf-8"))

    # -- entrenamiento -------------------------------------------------------
    def entrenar(self, nombre: str, cfg: dict, epocas=200, teacher=None, alpha=0.9, T=4.0,
                 seed=0, extra=()) -> dict:
        """Entrena con entrenar.py de la cátedra registrando `cfg` en CONFIGS.

        Con teacher (ruta a un .pth con cfg + state_dict) usa la pérdida de Hinton.
        Si cfg trae "act": "relu6", las ReLU de esa red pasan a ReLU6 (se exportan como
        Clip). El docente no cambia salvo que su propio cfg lo pida. La clave queda
        guardada en el cfg del .pth.
        Guarda <nombre>.pth, <nombre>.onnx y <nombre>.log.json en self.salidas.
        """
        codigo = ("import ast, sys\n"
                  "import modelos\n"
                  + _CONSTRUIR_CON_ACT +
                  "modelos.CONFIGS[sys.argv[1]] = ast.literal_eval(sys.argv.pop(2))\n"
                  "import entrenar\n"
                  "entrenar.construir = modelos.construir\n"
                  "entrenar.main()\n")
        args = ["-c", codigo, nombre, repr(cfg), "--epocas", epocas, "--seed", seed,
                "--nombre", nombre, "--salidas", self.salidas, *extra]
        if teacher is not None:
            args += ["--teacher", teacher, "--alpha", alpha, "--T", T]
        self.python(*args)
        if not self.tiene_activacion(nombre, cfg):
            raise RuntimeError(f"{nombre}.onnx no tiene la activación pedida en cfg "
                               f"({cfg.get('act', 'relu')}). ¿utilidades_tp.py está actualizado?")
        return json.loads((self.salidas / f"{nombre}.log.json").read_text(encoding="utf-8"))

    def qat(self, base: str, nombre: str, epocas=10, lr=1e-4, alpha=0.5, T=2.0, seed=0) -> dict:
        """QAT que imita la cuantización de esp-ppq para ESP32-S3 (ver qat_espdl.py).

        Parte de <base>.pth (float) y deja <nombre>.onnx/.pth/.log.json en self.salidas
        con la mejor época según la accuracy int8 en validación.
        """
        self.python(REPO / "qat_espdl.py", self.salidas / f"{base}.pth", nombre,
                    "--epocas", epocas, "--lr", lr, "--alpha", alpha, "--T", T,
                    "--seed", seed, "--salidas", self.salidas)
        return json.loads((self.salidas / f"{nombre}.log.json").read_text(encoding="utf-8"))

    def tiene_activacion(self, nombre: str, cfg: dict) -> bool:
        """True si <nombre>.onnx existe y usa la activación de cfg (ReLU6 se exporta como Clip)."""
        onnx_ = self.salidas / f"{nombre}.onnx"
        if not onnx_.is_file():
            return False
        ops = self.python("-c", "import onnx, sys; print(' '.join(sorted({n.op_type for n in "
                          "onnx.load(sys.argv[1]).graph.node})))", onnx_,
                          capturar=True).splitlines()[-1].split()
        if cfg.get("act", "relu") == "relu6":
            return "Clip" in ops and "Relu" not in ops
        return "Relu" in ops

    def acortar_nombres(self, nombre: str) -> None:
        """Reemplaza los nombres de nodos y tensores de <nombre>.onnx por n0, t0, ...

        No cambia el cálculo: sólo el texto que esp-ppq copia al .espdl (unos 4 KB
        menos en la compacta). La entrada y la salida conservan su nombre. Es idempotente.
        """
        codigo = r"""
import sys, onnx
ruta = sys.argv[1]
m = onnx.load(ruta)
g = m.graph
fijos = {v.name for v in g.input} | {v.name for v in g.output}
mapa = {}
def corto(x):
    if not x or x in fijos:
        return x
    return mapa.setdefault(x, f"t{len(mapa)}")
for i, nodo in enumerate(g.node):
    nodo.name = f"n{i}"
    nodo.input[:] = [corto(x) for x in nodo.input]
    nodo.output[:] = [corto(x) for x in nodo.output]
for t in g.initializer:
    t.name = corto(t.name)
for v in g.value_info:
    v.name = corto(v.name)
onnx.checker.check_model(m)
onnx.save(m, ruta)
print(f"nombres acortados: {len(g.node)} nodos, {len(mapa)} tensores")
"""
        self.python("-c", codigo, self.salidas / f"{nombre}.onnx")

    # -- evaluación ----------------------------------------------------------
    def medir_validacion(self, nombre: str, device="cpu") -> dict:
        """Cuantiza con la configuración del evaluador y mide en validación.

        Calibra con las primeras 512 imágenes de val (igual que evaluar.py) y mide
        float e int8 en las 4 488 restantes. El test queda para el modelo elegido.
        """
        onnx = self.salidas / f"{nombre}.onnx"
        rapido = self.medir_rapido(onnx)
        destino = self.salidas / f"{nombre}_validacion.json"
        codigo = r"""
import json, sys
from pathlib import Path
from tempfile import TemporaryDirectory
import onnx
from datos import cargar_splits, normalizar
from evaluar import N_CALIB, accuracy_float, accuracy_ppq, cuantizar, silencio, simplificar

modelo, destino, device = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
imagenes, etiquetas = cargar_splits()["val"]
xv = normalizar(imagenes[:N_CALIB])
calibracion = [xv[i:i + 32] for i in range(0, N_CALIB, 32)]
x_val, y_val = normalizar(imagenes[N_CALIB:]), etiquetas[N_CALIB:]
res = {}
with TemporaryDirectory() as tmp:
    simpl, espdl = Path(tmp) / "simpl.onnx", Path(tmp) / "modelo.espdl"
    onnx.save(simplificar(onnx.load(str(modelo))), str(simpl))
    print(f"Cuantizando y midiendo en {len(y_val)} imágenes de validación...", flush=True)
    with silencio():
        grafo = cuantizar(simpl, espdl, calibracion, device)
        res["acc_int8"] = accuracy_ppq(grafo, x_val, y_val, device)
    res["acc_float"] = accuracy_float(simpl, x_val, y_val)
    res["pesos_bytes"] = espdl.stat().st_size
res.update(particion="validacion", n_calibracion=N_CALIB, n_validacion=len(y_val))
destino.write_text(json.dumps(res, indent=2), encoding="utf-8")
"""
        self.python("-c", codigo, onnx, destino, device)
        resultado = dict(rapido, **json.loads(destino.read_text(encoding="utf-8")))
        destino.write_text(json.dumps(resultado, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Pesos (.espdl):   {resultado['pesos_bytes'] / 1024:.1f} KB")
        print(f"Accuracy float:   {resultado['acc_float']:.2%}")
        print(f"Accuracy int8:    {resultado['acc_int8']:.2%}  "
              f"(caída {100 * (resultado['acc_float'] - resultado['acc_int8']):+.2f} pp)")
        return resultado

    def evaluar_oficial(self, nombre: str) -> dict:
        """Evaluación oficial en test (CPU). Usar sólo con el modelo ya elegido."""
        informe = self.salidas / f"{nombre}_oficial.json"
        self.python("evaluar.py", self.salidas / f"{nombre}.onnx", "--device", "cpu",
                    "--json", informe, "--espdl", self.salidas / f"{nombre}.espdl")
        return json.loads(informe.read_text(encoding="utf-8"))

    # -- registro de experimentos -------------------------------------------
    def cargar_registro(self) -> list[dict]:
        if self.registro.is_file():
            return json.loads(self.registro.read_text(encoding="utf-8"))
        return []

    def registrar(self, experimento: str, tecnica: str, metricas: dict, notas: str = "",
                  **extra) -> dict:
        """Agrega (o reemplaza) una fila del registro de experimentos."""
        fila = {"experimento": experimento, "tecnica": tecnica, "notas": notas,
                "fecha": datetime.now().strftime("%Y-%m-%d %H:%M"), **extra}
        for clave in ("parametros", "macs", "pico_activaciones_bytes", "pesos_bytes",
                      "acc_float", "acc_int8", "particion", "val_final"):
            if clave in metricas:
                fila[clave] = metricas[clave]
        if "pesos_bytes" in fila and "macs" in fila:
            fila["score"] = 0.5 * fila["pesos_bytes"] / BASE_BYTES + 0.5 * fila["macs"] / BASE_MACS
        filas = [f for f in self.cargar_registro() if f["experimento"] != experimento]
        filas.append(fila)
        self.registro.parent.mkdir(parents=True, exist_ok=True)
        self.registro.write_text(json.dumps(filas, indent=2, ensure_ascii=False), encoding="utf-8")
        return fila

    def guardar_en_repo(self, nombre: str, sufijos=(".onnx", ".pth", ".log.json",
                                                   "_validacion.json", "_oficial.json")):
        """Copia los archivos de un modelo a salidas/ del repo del grupo para versionarlos."""
        destino = REPO / "salidas"
        destino.mkdir(exist_ok=True)
        for sufijo in sufijos:
            origen = self.salidas / f"{nombre}{sufijo}"
            if origen.is_file():
                shutil.copy2(origen, destino / origen.name)
                print(f"Copiado: salidas/{origen.name}")


# ---------------------------------------------------------------------------
# Tabla y gráficos (corren en el kernel del notebook: sólo usan la librería
# estándar y, para el gráfico, matplotlib si está instalado)
# ---------------------------------------------------------------------------

NIVELES = {  # nombre: (pesos_max, activ_max, macs_max, acc_min)
    "Bronce": (163_840, 32_768, 30_000_000, 0.63),
    "Plata": (131_072, 24_576, 8_000_000, 0.62),
    "Oro": (65_536, 16_384, 2_000_000, 0.52),
}


def niveles_que_cumple(fila: dict, con_accuracy=True) -> list[str]:
    cumple = []
    for nombre, (pesos, activ, macs, acc) in NIVELES.items():
        try:
            ok = (fila["pesos_bytes"] <= pesos and fila["pico_activaciones_bytes"] <= activ
                  and fila["macs"] <= macs)
            if con_accuracy:
                ok = ok and fila.get("acc_int8", 0) >= acc
        except KeyError:
            ok = False
        if ok:
            cumple.append(nombre)
    return cumple


def tabla(filas: list[dict], filtro: str | None = None) -> None:
    """Imprime la tabla comparativa del registro (filtro: texto en el nombre)."""
    if filtro:
        filas = [f for f in filas if filtro in f["experimento"]]
    enc = (f"{'Experimento':<26} {'Técnica':<24} {'Params':>8} {'MACs':>8} {'Pico':>7} "
           f"{'.espdl':>8} {'Float':>7} {'INT8':>7} {'Score':>7}  Niveles*")
    print(enc)
    print("-" * len(enc))

    def fmt(valor, f):
        return f(valor) if valor is not None else "—"

    for f in filas:
        print(f"{f['experimento']:<26} {f['tecnica'][:24]:<24} "
              f"{fmt(f.get('parametros'), lambda v: f'{v / 1e3:.1f}K'):>8} "
              f"{fmt(f.get('macs'), lambda v: f'{v / 1e6:.2f}M'):>8} "
              f"{fmt(f.get('pico_activaciones_bytes'), lambda v: f'{v / 1024:.1f}K'):>7} "
              f"{fmt(f.get('pesos_bytes'), lambda v: f'{v / 1024:.1f}K'):>8} "
              f"{fmt(f.get('acc_float'), lambda v: f'{v:.2%}'):>7} "
              f"{fmt(f.get('acc_int8'), lambda v: f'{v:.2%}'):>7} "
              f"{fmt(f.get('score'), lambda v: f'{v:.4f}'):>7}  "
              f"{', '.join(niveles_que_cumple(f)) or '—'}")
    print("\n* Niveles con la accuracy de validación: orientativo, la oficial es la de test.")


def grafico_pareto(filas: list[dict], destino=None):
    """Accuracy int8 contra score, con las accuracies mínimas de cada nivel."""
    import matplotlib.pyplot as plt

    puntos = [f for f in filas if f.get("acc_int8") is not None and f.get("score") is not None]
    fig, ax = plt.subplots(figsize=(8, 5))
    for f in puntos:
        ax.scatter(f["score"], 100 * f["acc_int8"], s=40)
        ax.annotate(f["experimento"], (f["score"], 100 * f["acc_int8"]), fontsize=8,
                    xytext=(4, 4), textcoords="offset points")
    for nombre, (_, _, _, acc) in NIVELES.items():
        ax.axhline(100 * acc, ls="--", lw=0.8, color="gray")
        ax.text(ax.get_xlim()[1], 100 * acc, f" {nombre} ≥ {acc:.0%}", va="center", fontsize=8)
    ax.set_xlabel("Score = ½·pesos/pesos_base + ½·MACs/MACs_base (menor es mejor)")
    ax.set_ylabel("Accuracy int8 (%)")
    ax.set_title("Accuracy contra score")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    if destino:
        fig.savefig(destino, dpi=150)
    return fig
