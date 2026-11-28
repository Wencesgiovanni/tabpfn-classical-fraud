"""Bootstrap pareado sobre la prueba completa (estudio ampliado).

Lee los puntajes de prueba que guarda ampliado_colab.py (puntajes/<grupo>/<modelo>__<variante>__
<tamaño>_rep<r>.npz) y las etiquetas de etiquetas_prueba.npz, y para cada tamaño de entrenamiento
compara TabPFN-3.5 con cada uno de los demás métodos en PR-AUC, ROC-AUC y recall a 5 % de FPR.

Procedimiento: en cada réplica se remuestrean con reemplazo las solicitudes de prueba, por
separado fraudes y legítimas (se conserva la prevalencia), y se usa el mismo remuestreo para todos
los métodos y repeticiones (bootstrap pareado). En cada réplica, la métrica de un método es la media
de sus 10 repeticiones, y la diferencia es TabPFN-3.5 menos el otro método. Se reportan la
diferencia observada, el intervalo percentil del 95 %, el valor p bootstrap bilateral
(2 x (k + 1) / (B + 1), con k el número menor de réplicas a cada lado de cero) y su corrección de Holm dentro de cada
(tamaño, métrica). Así se cuantifica la variabilidad debida a la muestra de prueba, que la prueba
de Wilcoxon sobre las repeticiones (variabilidad del entrenamiento) no incluye.

El entrenamiento con todas las solicitudes de los meses 0-4 ('todo') se compara con TabPFN-3.5
entrenado con el conjunto submuestreado completo.

Las métricas ponderadas por las frecuencias del remuestreo reproducen exactamente
average_precision_score, roc_auc_score y la interpolación de roc_curve de scikit-learn (empates
incluidos); el script lo comprueba al empezar.

Uso (desde esta carpeta):
  python bootstrap_pareado.py --puntajes <carpeta con puntajes/> --etiquetas <etiquetas_prueba.npz>
         [--replicas 2000] [--salida resultados_finales/ampliado] [--escenarios 1000,todo]
  python bootstrap_pareado.py --unir [--salida resultados_finales/ampliado]

Cada tamaño usa su propio generador aleatorio (semilla, posición del tamaño en ESCENARIOS), de modo
que el resultado no depende de qué tamaños se calculen juntos: se pueden correr en procesos
paralelos con --escenarios (cada uno escribe bootstrap_pareado_<tamaño>.csv) y unirlos con --unir.
"""
import argparse
import re
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

FPR_OBJETIVO = 0.05
REFERENCIA = ("TabPFN-3.5", "defecto")
METRICAS = ["pr_auc", "roc_auc", "recall_fpr5_test"]
ESCENARIOS = ["1000", "2500", "5000", "10000", "completo", "todo"]
PATRON = re.compile(r"(?P<modelo>.+)__(?P<variante>[^_]+)__(?P<escenario>[^_]+)_rep(?P<rep>\d+)\.npz")


class Corrida:
    """Puntajes de una corrida ordenados de mayor a menor, con los grupos de puntajes empatados (los
    umbrales de scikit-learn). Las métricas de un bloque de réplicas se calculan con una sola suma
    acumulada (falsos positivos) sobre las n solicitudes; AP y ROC-AUC solo necesitan los grupos que
    contienen fraudes."""

    def __init__(self, s, y):
        orden = np.argsort(-s, kind="mergesort")
        self.orden = orden
        ys = y[orden].astype(bool)
        ss = s[orden]
        fin = np.r_[np.flatnonzero(np.diff(ss) != 0), len(ss) - 1]   # última fila de cada grupo
        self.fin = fin
        grupo = np.repeat(np.arange(len(fin)), np.diff(np.r_[-1, fin]))
        self.pos = np.flatnonzero(ys)
        gpos = grupo[self.pos]
        self.gp, primero = np.unique(gpos, return_index=True)        # grupos con fraudes
        self.ultimo = np.r_[primero[1:], len(gpos)] - 1               # último fraude de cada uno
        self.fin_ant = np.where(self.gp > 0, fin[np.maximum(self.gp - 1, 0)], -1)
        self.npos_hasta = np.searchsorted(gpos, np.arange(len(fin)), side="right")

    def metricas(self, W):
        # Conteos enteros < 2**24: la suma acumulada en float32 es exacta
        b, filas = len(W), np.arange(len(W))
        Wo = W[:, self.orden].astype(np.float32)
        wp = Wo[:, self.pos].astype(np.float64)
        Wo[:, self.pos] = 0
        F = np.cumsum(Wo, axis=1, dtype=np.float32)               # falsos positivos acumulados
        TPc = np.c_[np.zeros(b), np.cumsum(wp, axis=1)]
        P, N = TPc[:, -1], F[:, -1].astype(np.float64)
        # AP y ROC-AUC: solo los grupos que contienen fraudes
        TPg = TPc[:, self.ultimo + 1]
        dTP = np.diff(np.c_[np.zeros(b), TPg], axis=1)
        FPg = F[:, self.fin[self.gp]].astype(np.float64)
        Tg = FPg + TPg
        prec = np.divide(TPg, Tg, out=np.zeros_like(TPg), where=Tg > 0)
        ap = np.sum(dTP * prec, axis=1) / P
        FPant = np.where(self.fin_ant >= 0, F[:, np.maximum(self.fin_ant, 0)].astype(np.float64), 0.0)
        auc = np.sum(dTP * (N[:, None] - FPg + 0.5 * (FPg - FPant)), axis=1) / (P * N)
        # recall a 5 % de FPR: interpolación lineal en la curva ROC (como np.interp)
        Fend = F[:, self.fin]
        j = np.sum(Fend * np.float32(1 / FPR_OBJETIVO) <= N[:, None].astype(np.float32), axis=1)
        G = Fend.shape[1]

        def punto(k):  # punto k de la curva con (0, 0) al inicio
            kk = np.clip(k - 1, 0, G - 1)
            x = np.where(k > 0, Fend[filas, kk].astype(np.float64) / N, 0.0)
            yv = np.where(k > 0, TPc[filas, self.npos_hasta[kk]] / P, 0.0)
            return x, yv
        x0, y0 = punto(j)
        x1, y1 = punto(np.minimum(j + 1, G))
        with np.errstate(invalid="ignore", divide="ignore"):
            rec5 = np.where((x0 == FPR_OBJETIVO) | (x1 == x0), y0,
                            y0 + (y1 - y0) * (FPR_OBJETIVO - x0) / (x1 - x0))
        return {"pr_auc": ap, "roc_auc": auc, "recall_fpr5_test": rec5}


def comprobar(s, y, w):
    """Compara con scikit-learn sin pesos y con los pesos de una réplica (sample_weight)."""
    c = Corrida(s, y)
    for pesos in (np.ones(len(y)), w):
        m = c.metricas(pesos[None, :])
        fpr, tpr, _ = roc_curve(y, s, sample_weight=pesos)
        ref = {"pr_auc": average_precision_score(y, s, sample_weight=pesos),
               "roc_auc": roc_auc_score(y, s, sample_weight=pesos),
               "recall_fpr5_test": float(np.interp(FPR_OBJETIVO, fpr, tpr))}
        for k, v in ref.items():
            assert abs(m[k][0] - v) < 1e-9, (k, m[k][0], v)


def cargar(carpeta, escenarios=None):
    corridas = defaultdict(dict)  # (modelo, variante, escenario) -> {rep: puntajes}
    for f in sorted(Path(carpeta).rglob("*.npz")):
        m = PATRON.fullmatch(f.name)
        if m and "_prueba" not in f.parent.name and (escenarios is None or
                                                    m["escenario"] in escenarios):
            clave = (m["modelo"].replace("_", " "), m["variante"], m["escenario"])
            corridas[clave][int(m["rep"])] = np.load(f)["s_te"].astype(np.float64)
    return corridas


def holm(p):
    p = np.asarray(p, dtype=float)
    orden = np.argsort(p)
    aj = np.empty_like(p)
    acumulado = 0.0
    for k, i in enumerate(orden):
        acumulado = max(acumulado, (len(p) - k) * p[i])
        aj[i] = min(1.0, acumulado)
    return aj


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--puntajes")
    ap.add_argument("--etiquetas")
    ap.add_argument("--escenarios", help="tamaños a calcular, separados por comas (por defecto, todos)")
    ap.add_argument("--unir", action="store_true",
                    help="solo une los bootstrap_pareado_<tamaño>.csv en bootstrap_pareado.csv")
    ap.add_argument("--replicas", type=int, default=2000)
    ap.add_argument("--bloque", type=int, default=50, help="réplicas por bloque (memoria)")
    ap.add_argument("--semilla", type=int, default=2026)
    ap.add_argument("--salida", default="resultados_finales/ampliado")
    args = ap.parse_args()
    salida = Path(args.salida)
    if args.unir:
        unir(salida)
        return
    if not (args.puntajes and args.etiquetas):
        ap.error("--puntajes y --etiquetas son obligatorios salvo con --unir")

    y = np.load(args.etiquetas)["y"].astype(int)
    pedidos = args.escenarios.split(",") if args.escenarios else None
    # 'todo' se compara con TabPFN-3.5 entrenado con el conjunto submuestreado completo
    corridas = cargar(args.puntajes, None if pedidos is None else
                      set(pedidos) | ({"completo"} if "todo" in pedidos else set()))
    print(f"{len(corridas)} métodos/escenarios; prueba {len(y):,} ({y.sum()} fraudes)")
    for clave, reps in corridas.items():
        if len(reps) != 10:
            print(f"AVISO: {clave} tiene {len(reps)} repeticiones")

    escenarios = [e for e in ESCENARIOS if any(k[2] == e for k in corridas)]
    if pedidos:
        escenarios = [e for e in escenarios if e in pedidos]
    grupos = []  # (etiqueta, referencia, [métodos])
    for esc in escenarios:
        ref = REFERENCIA + ("completo" if esc == "todo" else esc,)
        if ref not in corridas:
            continue
        otros = [k for k in corridas if k[2] == esc and k != ref]
        grupos.append((esc, ref, otros))

    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    r0 = np.random.default_rng(0)
    w0 = (np.bincount(r0.choice(pos, len(pos)), minlength=len(y)) +
          np.bincount(r0.choice(neg, len(neg)), minlength=len(y))).astype(float)
    for reps in list(corridas.values())[:3]:
        comprobar(next(iter(reps.values())), y, w0)
    print("Métricas comprobadas con scikit-learn (con y sin pesos de réplica)", flush=True)
    salida.mkdir(parents=True, exist_ok=True)
    for esc, ref, otros in grupos:
        rng = np.random.default_rng([args.semilla, ESCENARIOS.index(esc)])
        filas = []
        metodos = [ref] + otros
        objetos = {k: [Corrida(s, y) for _, s in sorted(corridas[k].items())] for k in metodos}
        obs = {k: {m: np.mean([c.metricas(np.ones((1, len(y))))[m][0] for c in objetos[k]])
                   for m in METRICAS} for k in metodos}
        boot = {k: {m: [] for m in METRICAS} for k in metodos}
        for inicio in range(0, args.replicas, args.bloque):
            b = min(args.bloque, args.replicas - inicio)
            W = np.zeros((b, len(y)), dtype=np.float32)
            for i in range(b):
                W[i] += np.bincount(rng.choice(pos, len(pos)), minlength=len(y))
                W[i] += np.bincount(rng.choice(neg, len(neg)), minlength=len(y))
            for k in metodos:
                vals = [c.metricas(W) for c in objetos[k]]
                for m in METRICAS:
                    boot[k][m].append(np.mean([v[m] for v in vals], axis=0))
            print(f"  {esc}: {inicio + b}/{args.replicas} réplicas", flush=True)
        for k in metodos:
            for m in METRICAS:
                boot[k][m] = np.concatenate(boot[k][m])
        for m in METRICAS:
            bloque_filas = []
            for k in otros:
                d = boot[ref][m] - boot[k][m]
                # (k + 1) / (B + 1): nunca 0 con un número finito de réplicas
                p = min(1.0, 2 * (min(np.sum(d <= 0), np.sum(d >= 0)) + 1) / (len(d) + 1))
                bloque_filas.append({"escenario": esc, "metrica": m, "referencia": " ".join(ref[:2]),
                                     "escenario_referencia": ref[2], "modelo": k[0],
                                     "variante": k[1], "media_referencia": obs[ref][m],
                                     "media_modelo": obs[k][m],
                                     "diferencia": obs[ref][m] - obs[k][m],
                                     "ic95_inf": np.quantile(d, 0.025),
                                     "ic95_sup": np.quantile(d, 0.975), "p_bootstrap": p})
            for f, p_aj in zip(bloque_filas, holm([f["p_bootstrap"] for f in bloque_filas])):
                f["p_holm"] = p_aj
            filas += bloque_filas
        pd.DataFrame(filas).to_csv(salida / f"bootstrap_pareado_{esc}.csv", index=False)
        print(f"Escrito: {salida / f'bootstrap_pareado_{esc}.csv'}", flush=True)
    if all((salida / f"bootstrap_pareado_{e}.csv").exists() for e in ESCENARIOS):
        unir(salida)


def unir(salida):
    faltan = [e for e in ESCENARIOS if not (salida / f"bootstrap_pareado_{e}.csv").exists()]
    if faltan:
        raise SystemExit(f"Faltan los tamaños: {faltan}")
    res = pd.concat([pd.read_csv(salida / f"bootstrap_pareado_{e}.csv", dtype={"escenario": str,
                                 "escenario_referencia": str}) for e in ESCENARIOS])
    res.to_csv(salida / "bootstrap_pareado.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        print(res[res.metrica == "pr_auc"][["escenario", "modelo", "variante", "diferencia",
                                            "ic95_inf", "ic95_sup", "p_holm"]].round(4))
    print("Escrito:", salida / "bootstrap_pareado.csv")


if __name__ == "__main__":
    main()
