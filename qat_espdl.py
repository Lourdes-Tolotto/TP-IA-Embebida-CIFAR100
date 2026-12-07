"""Entrenamiento consciente de la cuantización (QAT) que imita a esp-ppq para ESP32-S3.

Parte de un checkpoint float (.pth de entrenar.py) y lo ajusta unas pocas épocas
simulando en el forward la misma cuantización int8 que aplica evaluar.py:

- BatchNorm plegada en la convolución (esp-ppq la pliega antes de cuantizar).
- Pesos: int8 simétrico, una escala por tensor, potencia de 2 redondeada hacia arriba
  (minmax: escala = 2^ceil(log2(2·max|w| / 255))).
- Activaciones: int8 simétrico, una escala por tensor, potencia de 2. Las escalas no se
  estiman acá: se le piden al propio esp-ppq (calibración KL con las mismas 512 imágenes
  que usa el evaluador) al empezar cada época, así coinciden con las del evaluador.
- Suma residual: esp-ppq alinea las dos entradas del Add a la escala de su salida
  ("Align to Output"); acá se hace lo mismo.

El gradiente atraviesa el redondeo con el estimador straight-through (STE).
La pérdida combina CE con la destilación desde el mismo modelo en float.
Al terminar exporta <nombre>.onnx y <nombre>.pth con el mejor epoch según la accuracy
int8 en validación (4.488 imágenes, igual que medir_validacion).

Uso (desde la carpeta de la cátedra, en el entorno de uv):
    python qat_espdl.py base.pth nombre --epocas 10 --lr 0.005 --salidas salidas/
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, os.getcwd())  # módulos de la cátedra

import onnx
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as P

import modelos
from datos import augment, batches, cargar_splits, normalizar
from evaluar import N_CALIB, accuracy_ppq, cuantizar, silencio, simplificar
from modelos import Basic, construir, exportar_onnx

QMIN, QMAX = -128, 127
ACTIVO = {"on": True}  # se apaga para exportar o medir en float


# -- cuantización simulada ----------------------------------------------------
def fake_quant(x: torch.Tensor, escala: float) -> torch.Tensor:
    """Cuantiza y descuantiza con STE (gradiente 1 dentro del rango, 0 fuera)."""
    if not ACTIVO["on"] or escala is None:
        return x
    q = torch.clamp(torch.round(x / escala), QMIN, QMAX) * escala
    dentro = ((x / escala) >= QMIN - 0.5) & ((x / escala) <= QMAX + 0.5)
    return torch.where(dentro, x + (q - x).detach(), q.detach())


def escala_pesos(w: torch.Tensor) -> float:
    m = w.detach().abs().max().clamp_min(1e-8)
    return float(2.0 ** torch.ceil(torch.log2(2 * m / (QMAX - QMIN))))


class PesoCuantizado(nn.Module):
    def forward(self, w):
        return fake_quant(w, escala_pesos(w))


# -- preparación del modelo -----------------------------------------------------
def plegar_bn(red: nn.Module) -> None:
    """Reemplaza cada (Conv, BN) de conv_bn por una Conv con bias equivalente."""
    for mod in red.modules():
        if isinstance(mod, nn.Sequential) and len(mod) >= 2 and isinstance(mod[0], nn.Conv2d) \
                and isinstance(mod[1], nn.BatchNorm2d):
            conv, bn = mod[0], mod[1]
            k = bn.weight / torch.sqrt(bn.running_var + bn.eps)
            nueva = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
                              conv.padding, groups=conv.groups, bias=True)
            with torch.no_grad():
                nueva.weight.copy_(conv.weight * k.view(-1, 1, 1, 1))
                b = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
                nueva.bias.copy_(bn.bias + (b - bn.running_mean) * k)
            mod[0], mod[1] = nueva, nn.Identity()


class Escalas:
    """Escalas de activación por módulo, leídas del grafo cuantizado de esp-ppq."""

    def __init__(self):
        self.entrada = None
        self.salida = {}   # ruta del módulo -> escala de su salida (ReLU, pool, fc)
        self.suma = {}     # ruta del bloque Basic -> escala del Add

    @staticmethod
    def ruta(nombre_op: str) -> str:
        partes = nombre_op.strip("/").split("/")[:-1]
        if len(partes) == 1:
            return partes[0]
        bloque, ultima = partes[1], partes[-1]
        return ultima if ultima.startswith(bloque) else f"{bloque}.{ultima}"

    def leer(self, grafo, modulos: dict) -> None:
        for op in grafo.topological_sort():
            cfg = op.config
            if self.entrada is None and op.inputs and op.inputs[0].name == "input":
                self.entrada = float(cfg.input_quantization_config[0].scale)
            escala = float(cfg.output_quantization_config[0].scale)
            if op.type == "Add":
                self.suma[self.ruta(op.name)] = escala
            elif op.type in {"Relu", "Clip", "GlobalAveragePool", "Gemm"}:
                self.salida[self.ruta(op.name)] = escala
        faltan = [r for r in list(self.salida) + list(self.suma) if r not in modulos]
        if faltan:
            raise RuntimeError(f"No encuentro estos módulos en el modelo: {faltan}")


def instrumentar(red: nn.Module, escalas: Escalas) -> None:
    """Agrega la cuantización simulada de pesos y activaciones."""
    for mod in red.modules():
        if isinstance(mod, (nn.Conv2d, nn.Linear)):
            P.register_parametrization(mod, "weight", PesoCuantizado())
    red.register_forward_pre_hook(lambda m, a: (fake_quant(a[0], escalas.entrada),))
    for ruta, mod in red.named_modules():
        if isinstance(mod, (nn.ReLU, nn.ReLU6, nn.AdaptiveAvgPool2d, nn.Linear)):
            mod.register_forward_hook(
                lambda m, a, y, ruta=ruta: fake_quant(y, escalas.salida.get(ruta)))
        if isinstance(mod, Basic):
            def forward(x, b=mod, ruta=ruta):
                s = escalas.suma.get(ruta)
                r = x if b.atajo is None else b.atajo(x)
                return b.relu(fake_quant(fake_quant(b.c2(b.c1(x)), s) + fake_quant(r, s), s))
            mod.forward = forward


# -- medición con esp-ppq -----------------------------------------------------------
def medir_ppq(red, calib, x_val, y_val, escalas: Escalas | None, modulos: dict):
    """Exporta el modelo actual, lo cuantiza como el evaluador y devuelve la accuracy int8.
    Si se pasa `escalas`, las actualiza con las del grafo cuantizado."""
    ACTIVO["on"] = False
    try:
        with TemporaryDirectory() as tmp:
            crudo, simpl = Path(tmp) / "m.onnx", Path(tmp) / "s.onnx"
            exportar_onnx(red, crudo)
            onnx.save(simplificar(onnx.load(str(crudo))), str(simpl))
            with silencio():
                grafo = cuantizar(simpl, Path(tmp) / "m.espdl", calib, "cpu")
                acc = accuracy_ppq(grafo, x_val, y_val, "cpu") if x_val is not None else None
            if escalas is not None:
                escalas.leer(grafo, modulos)
    finally:
        ACTIVO["on"] = True
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base", type=Path, help=".pth float de partida")
    ap.add_argument("nombre")
    ap.add_argument("--epocas", type=int, default=10)
    ap.add_argument("--lr", type=float, default=0.005)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--alpha", type=float, default=0.5, help="peso de la destilación del float")
    ap.add_argument("--T", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--salidas", type=Path, default=Path("salidas"))
    ap.add_argument("--max_pasos", type=int, default=0, help="sólo para pruebas: corta cada época")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    args.salidas.mkdir(parents=True, exist_ok=True)

    d = cargar_splits()
    xtr, ytr = normalizar(d["train"][0]), d["train"][1]
    img_val, y_val_all = d["val"]
    xv = normalizar(img_val)
    calib = [xv[i:i + 32] for i in range(0, N_CALIB, 32)]          # igual que el evaluador
    x_val, y_val = xv[N_CALIB:], y_val_all[N_CALIB:]                # 4.488 de validación

    ck = torch.load(args.base, map_location="cpu", weights_only=False)
    cfg = ck["cfg"]
    docente = construir(cfg)
    docente.load_state_dict(ck["state_dict"])
    if cfg.get("act") == "relu6":
        raise SystemExit("QAT con ReLU6 todavía no está soportado en este script.")
    red = construir(cfg)
    red.load_state_dict(ck["state_dict"])
    red.eval()
    plegar_bn(red)
    modulos = dict(red.named_modules())

    escalas = Escalas()
    acc0 = medir_ppq(red, calib, x_val, y_val, escalas, modulos)
    print(f"[{args.nombre}] punto de partida: int8 val {acc0:.4f}", flush=True)
    instrumentar(red, escalas)
    with torch.no_grad():
        sim = sum((red(x_val[i:i + 500]).argmax(1) == y_val[i:i + 500]).sum().item()
                  for i in range(0, len(x_val), 500)) / len(x_val)
    print(f"[{args.nombre}] simulación propia: int8 val {sim:.4f} "
          f"(si difiere mucho de esp-ppq, la simulación no lo imita bien)", flush=True)

    red, docente = red.to(dev), docente.to(dev).eval()
    xtr, ytr = xtr.to(dev), ytr.to(dev)
    opt = torch.optim.SGD(red.parameters(), lr=args.lr, momentum=0.9, nesterov=True,
                          weight_decay=args.wd)
    pasos = args.epocas * ((len(xtr) + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, pasos)

    # La época 0 es el punto de partida: si ninguna época la mejora, se exporta tal cual.
    mejor = {"acc_int8": acc0, "epoca": 0,
             "state": {k: v.detach().cpu().clone() for k, v in red.state_dict().items()}}
    hist, t0 = [{"epoca": 0, "int8_val": acc0}], time.time()
    for ep in range(1, args.epocas + 1):
        red.train()
        for paso, (xb, yb) in enumerate(batches(xtr, ytr, args.bs, shuffle=True)):
            if args.max_pasos and paso >= args.max_pasos:
                break
            xb = augment(xb)
            s = red(xb)
            with torch.no_grad():
                t = docente(xb)
            kd = F.kl_div(F.log_softmax(s / args.T, 1), F.softmax(t / args.T, 1),
                          reduction="batchmean") * args.T ** 2
            loss = args.alpha * kd + (1 - args.alpha) * F.cross_entropy(s, yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            if args.max_pasos and paso % 20 == 0:
                print(f"  paso {paso} loss {loss.item():.3f} kd {kd.item():.3f}", flush=True)
        red.eval().cpu()
        acc = medir_ppq(red, calib, x_val, y_val, escalas, modulos)  # mide y recalibra
        red.to(dev)
        hist.append({"epoca": ep, "int8_val": acc, "seg": round(time.time() - t0)})
        print(f"[{args.nombre}] ep {ep:3d}  int8 val {acc:.4f}  ({time.time() - t0:.0f}s)", flush=True)
        if acc > mejor["acc_int8"]:
            mejor = {"acc_int8": acc, "epoca": ep,
                     "state": {k: v.detach().cpu().clone() for k, v in red.state_dict().items()}}

    # Exporta el mejor epoch con pesos en la grilla int8 y sin la cuantización simulada.
    red = red.cpu().eval()
    red.load_state_dict(mejor["state"])
    for mod in red.modules():
        if P.is_parametrized(mod, "weight"):
            P.remove_parametrizations(mod, "weight", leave_parametrized=True)
    ACTIVO["on"] = False
    exportar_onnx(red, args.salidas / f"{args.nombre}.onnx")
    torch.save({"cfg": cfg, "bn_plegada": True, "state_dict": red.state_dict()},
               args.salidas / f"{args.nombre}.pth")
    (args.salidas / f"{args.nombre}.log.json").write_text(json.dumps(
        {"modelo": args.nombre, "base": str(args.base), "tecnica": "QAT esp-ppq (S3)",
         "args": {k: str(v) for k, v in vars(args).items()},
         "mejor_epoca": mejor["epoca"], "int8_val_mejor": mejor["acc_int8"],
         "historia": hist}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[{args.nombre}] listo: mejor época {mejor['epoca']} con int8 val "
          f"{mejor['acc_int8']:.4f} (partida {acc0:.4f})", flush=True)


if __name__ == "__main__":
    main()
