"""Estudio ampliado en Google Colab (A100): prueba completa, LightGBM, CatBoost, Optuna y el
entrenamiento con todas las solicitudes de los meses 0-4.

Usa el paquete de exportar_para_colab.py --conjunto ampliado (paquete_colab/ampliado/): los mismos
50 conjuntos de entrenamiento (5 tamaños x 10 repeticiones), la misma validación (20,000
solicitudes del mes 5) y el mismo preprocesamiento que el estudio principal, pero evaluando en la
prueba completa (las 205,011 solicitudes de los meses 6-7). Guarda los puntajes de prueba de cada
modelo (puntajes/<grupo>/...npz) para el bootstrap pareado (bootstrap_pareado.py).

Grupos (cada uno con su entorno, ver el cuaderno colab/ampliado_en_colab.ipynb):
  reajuste   los modelos no boosting del estudio principal sobre la prueba completa: SVM lineal,
             Logistic L1, Ridge, Random Forest, MLP sklearn y Red Keras, por defecto y ajustados
             (con los hiperparámetros que eligió la búsqueda aleatoria de 20 configuraciones del
             estudio, leídos de resultados_publicados.csv, sin repetir la búsqueda), y TabPFN v2
             (hasta 10,000 filas)
                                                                    (Python 3.9, tabpfn 2.1.3)
  boosting   XGBoost, LightGBM y CatBoost, por defecto y ajustados; en los tres, el ajuste es con
             Optuna (100 ensayos, TPE, PR-AUC en validación, parada temprana por log-loss en
             validación) y reemplaza la búsqueda aleatoria de 20 configuraciones del estudio
             principal. Mismos 5 tamaños, filas, semillas y métricas
                                                                    (Python 3.9)
  todo       los mismos tres boosting entrenados con las 675,666 solicitudes de los meses 0-4,
             sin submuestreo: por defecto con 10 semillas; Optuna en la repetición 0 y las
             repeticiones 1-9 reentrenan esos hiperparámetros con su semilla      (Python 3.9)
  tabpfn35   TabPFN-3.5, 5 tamaños                                  (Python de Colab, tabpfn 9.1.0)

Comprobaciones: la huella SHA-256 de cada matriz de prueba preprocesada debe coincidir con la del
paquete, y para los modelos del estudio principal se compara el PR-AUC en la submuestra de 50,000
(contenida en la prueba completa) con el publicado.

Los resultados se guardan fila por fila en <carpeta>/resultados_<grupo>.csv (con --modelos,
resultados_<grupo>_<modelos>.csv, para poder repartir un grupo entre sesiones simultáneas de Colab);
si la sesión se corta, al volver a ejecutar el mismo comando continúa donde se quedó.

Uso (en Colab, desde paquete_colab/):
  !python ampliado_colab.py --grupo boosting --prueba-rapida
  !python ampliado_colab.py --grupo boosting [--modelos CatBoost] [--reps 10]
"""
import argparse
import hashlib
import json
import os
import platform
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TABPFN_NO_BROWSER", "1")
# Colab define MPLBACKEND con el backend de sus cuadernos, que no existe en el entorno de
# Python 3.9; LightGBM importa matplotlib y fallaría
os.environ["MPLBACKEND"] = "Agg"

from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve  # noqa: E402

import experimento_fraude as ef  # noqa: E402

TAMANOS = ["1000", "2500", "5000", "10000", "completo"]
REAJUSTE = ["SVM lineal", "Logistic L1", "Ridge", "Random Forest", "MLP sklearn",
            "Red Keras"]
BOOSTING = ["XGBoost", "LightGBM", "CatBoost"]
ENSAYOS_OPTUNA = 100
RONDAS_MAX, PACIENCIA = 2000, 100


class Args:
    """Valores del protocolo del artículo."""
    tabpfn_estimadores = 8
    tabpfn_lote = 5000
    keras_epocas = 10
    keras_lote = 256
    proporcion_fraude = 0.10


def huella(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]


def modelo_cpu():
    try:
        for linea in Path("/proc/cpuinfo").read_text().splitlines():
            if linea.startswith("model name"):
                return linea.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor()


def sincronizar():
    ef.sincronizar_gpu()


# ----------------------------------------------------------------------------- boosting
def crear_boosting(nombre, semilla, p, gpu):
    """p = None: configuración por defecto (XGBoost: la del estudio principal; LightGBM y
    CatBoost: las de cada biblioteca). Con p: hasta RONDAS_MAX árboles con parada temprana."""
    if nombre == "XGBoost":
        from xgboost import XGBClassifier
        if p is None:
            m = ef.crear_modelo("XGBoost", semilla, Args)
            return m.set_params(device="cuda") if gpu else m
        return XGBClassifier(n_estimators=RONDAS_MAX, early_stopping_rounds=PACIENCIA,
                             eval_metric="logloss", tree_method="hist",
                             device="cuda" if gpu else "cpu", n_jobs=-1, random_state=semilla, **p)
    if nombre == "LightGBM":
        from lightgbm import LGBMClassifier
        if p is None:
            return LGBMClassifier(random_state=semilla, n_jobs=-1, verbose=-1)
        return LGBMClassifier(n_estimators=RONDAS_MAX, subsample_freq=1, random_state=semilla,
                              n_jobs=-1, verbose=-1, **p)
    if nombre == "CatBoost":
        from catboost import CatBoostClassifier
        comun = dict(random_seed=semilla, verbose=0, allow_writing_files=False,
                     task_type="GPU" if gpu else "CPU")
        if not gpu:
            comun["thread_count"] = -1
        if p is None:
            return CatBoostClassifier(**comun)
        return CatBoostClassifier(iterations=RONDAS_MAX, od_type="Iter", od_wait=PACIENCIA,
                                  use_best_model=True, eval_metric="Logloss",
                                  bootstrap_type="Bernoulli", **comun, **p)
    raise ValueError(nombre)


def ajustar_boosting(nombre, m, Ptr, ytr, Pv, yv, temprana):
    if not temprana:
        return m.fit(Ptr, ytr)
    if nombre == "XGBoost":
        return m.fit(Ptr, ytr, eval_set=[(Pv, yv)], verbose=False)
    if nombre == "LightGBM":
        import lightgbm as lgb
        return m.fit(Ptr, ytr, eval_set=[(Pv, yv)], eval_metric="binary_logloss",
                     callbacks=[lgb.early_stopping(PACIENCIA, verbose=False)])
    return m.fit(Ptr, ytr, eval_set=(Pv, yv))


def mejor_iteracion(nombre, m):
    try:
        if nombre == "XGBoost":
            return int(m.best_iteration) + 1
        if nombre == "LightGBM":
            return int(m.best_iteration_)
        return int(m.get_best_iteration()) + 1
    except Exception:
        return np.nan


def espacio(nombre, trial, spw_max):
    """Espacios de búsqueda de Optuna (log para escalas). scale_pos_weight llega hasta el
    cociente legítimos/fraudes del conjunto de entrenamiento (9 con 10 % de fraude, ~99 en 'todo')."""
    f, i = trial.suggest_float, trial.suggest_int
    spw = f("scale_pos_weight", 1.0, max(1.0001, spw_max), log=True)
    if nombre == "XGBoost":
        return {"learning_rate": f("learning_rate", 0.005, 0.3, log=True),
                "max_depth": i("max_depth", 2, 12),
                "min_child_weight": f("min_child_weight", 0.5, 50, log=True),
                "subsample": f("subsample", 0.5, 1.0),
                "colsample_bytree": f("colsample_bytree", 0.4, 1.0),
                "gamma": f("gamma", 1e-3, 5.0, log=True),
                "reg_lambda": f("reg_lambda", 1e-3, 10, log=True),
                "reg_alpha": f("reg_alpha", 1e-3, 10, log=True), "scale_pos_weight": spw}
    if nombre == "LightGBM":
        return {"learning_rate": f("learning_rate", 0.005, 0.3, log=True),
                "num_leaves": i("num_leaves", 8, 512, log=True),
                "min_child_samples": i("min_child_samples", 5, 200, log=True),
                "subsample": f("subsample", 0.5, 1.0),
                "colsample_bytree": f("colsample_bytree", 0.4, 1.0),
                "reg_lambda": f("reg_lambda", 1e-3, 10, log=True),
                "reg_alpha": f("reg_alpha", 1e-3, 10, log=True), "scale_pos_weight": spw}
    if nombre == "CatBoost":
        return {"learning_rate": f("learning_rate", 0.01, 0.3, log=True),
                "depth": i("depth", 4, 10),
                "l2_leaf_reg": f("l2_leaf_reg", 1.0, 30.0, log=True),
                "random_strength": f("random_strength", 1e-3, 10.0, log=True),
                "subsample": f("subsample", 0.5, 1.0), "scale_pos_weight": spw}
    raise ValueError(nombre)


def optuna_boosting(nombre, semilla, Ptr, ytr, Pv, yv, ensayos, gpu):
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    spw_max = float((ytr == 0).sum()) / max(1, int((ytr == 1).sum()))
    mejor = {"ap": -np.inf}

    def objetivo(trial):
        p = espacio(nombre, trial, spw_max)
        m = crear_boosting(nombre, semilla, p, gpu)
        sincronizar()
        t0 = time.perf_counter()
        ajustar_boosting(nombre, m, Ptr, ytr, Pv, yv, temprana=True)
        sincronizar()
        t_fit = time.perf_counter() - t0
        s = ef.puntajes(m, Pv)
        ap = average_precision_score(yv, s)
        if ap > mejor["ap"]:
            mejor.update(ap=ap, modelo=m, params=p, t_fit=t_fit, s_val=s)
        return ap

    sampler = optuna.samplers.TPESampler(seed=semilla * 100 + BOOSTING.index(nombre))
    estudio = optuna.create_study(direction="maximize", sampler=sampler)
    t0 = time.perf_counter()
    estudio.optimize(objetivo, n_trials=ensayos)
    return mejor, time.perf_counter() - t0


# ----------------------------------------------------------------------------- una corrida
def correr(mod, var, semilla, Ptr, ytr, Pv, yv, Pt, grupo, args, params_fijos=None):
    """Devuelve (puntajes de validación, de prueba, modelo, tiempos, hiperparámetros)."""
    lote = Args.tabpfn_lote if mod in ef.FUNDACIONALES else None
    gpu = args.gpu_boosting and grupo == "todo"
    t_busqueda, params, iteracion = np.nan, "", np.nan
    if grupo in ("boosting", "todo"):
        if var == "defecto":
            modelo = crear_boosting(mod, semilla, None, gpu)
            sincronizar()
            t0 = time.perf_counter()
            ajustar_boosting(mod, modelo, Ptr, ytr, Pv, yv, temprana=False)
            sincronizar()
            t_ajuste = time.perf_counter() - t0
            s_val = ef.puntajes(modelo, Pv)
        elif params_fijos is not None:  # 'todo', repeticiones 1-9: hiperparámetros de la rep. 0
            modelo = crear_boosting(mod, semilla, params_fijos, gpu)
            sincronizar()
            t0 = time.perf_counter()
            ajustar_boosting(mod, modelo, Ptr, ytr, Pv, yv, temprana=True)
            sincronizar()
            t_ajuste = time.perf_counter() - t0
            s_val = ef.puntajes(modelo, Pv)
            params = json.dumps(params_fijos)
        else:
            mejor, t_busqueda = optuna_boosting(mod, semilla, Ptr, ytr, Pv, yv,
                                                args.ensayos, gpu)
            modelo, t_ajuste, s_val = mejor["modelo"], mejor["t_fit"], mejor["s_val"]
            params = json.dumps(mejor["params"])
        iteracion = mejor_iteracion(mod, modelo) if var != "defecto" else np.nan
    else:
        p = None
        if var == "ajustado":
            p = json.loads(params_fijos)
            for k in ("hidden_layer_sizes", "capas"):
                if k in p:
                    p[k] = tuple(p[k])
            params = params_fijos
        modelo = ef.crear_modelo(mod, semilla, Args, p)
        sincronizar()
        t0 = time.perf_counter()
        modelo.fit(Ptr, ytr)
        sincronizar()
        t_ajuste = time.perf_counter() - t0
        s_val = ef.puntajes(modelo, Pv, lote)
    sincronizar()
    t0 = time.perf_counter()
    s_te = ef.puntajes(modelo, Pt, lote)
    sincronizar()
    t_pred = time.perf_counter() - t0
    tiempos = {"t_ajuste_s": t_ajuste, "t_prediccion_s": t_pred, "t_busqueda_s": t_busqueda}
    return s_val, s_te, modelo, tiempos, params, iteracion


def metricas_basicas(y, s):
    fpr, tpr, _ = roc_curve(y, s)
    return {"pr_auc": average_precision_score(y, s), "roc_auc": roc_auc_score(y, s),
            "recall_fpr5_test": float(np.interp(ef.FPR_OBJETIVO, fpr, tpr))}


# ----------------------------------------------------------------------------- plan
def construir_plan(args):
    reps = args.reps or 10
    tamanos = args.tamanos.split(",") if args.tamanos else TAMANOS
    if args.grupo == "reajuste":
        modelos = args.modelos.split(",") if args.modelos else ["TabPFN"] + REAJUSTE
        plan = []
        for rep in range(reps):
            for tam in tamanos:
                if "TabPFN" in modelos and tam != "completo":
                    plan.append((tam, "defecto", rep, "TabPFN"))
                for var in ["defecto", "ajustado"]:
                    plan += [(tam, var, rep, m) for m in modelos if m != "TabPFN"]
        return plan
    if args.grupo == "boosting":
        modelos = args.modelos.split(",") if args.modelos else BOOSTING
        return [(tam, var, rep, m) for rep in range(reps) for tam in tamanos
                for m in modelos for var in ["defecto", "ajustado"]]
    if args.grupo == "todo":
        modelos = args.modelos.split(",") if args.modelos else BOOSTING
        return [("todo", var, rep, m) for rep in range(reps) for m in modelos
                for var in ["defecto", "ajustado"]]
    return [(tam, "defecto", rep, "TabPFN-3.5") for rep in range(reps) for tam in tamanos]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--carpeta", default="ampliado")
    ap.add_argument("--grupo", choices=["reajuste", "boosting", "todo", "tabpfn35"], required=True)
    ap.add_argument("--modelos", default=None, help="lista separada por comas (por defecto, todos)")
    ap.add_argument("--tamanos", default=None, help="lista separada por comas (por defecto, los 5)")
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--ensayos", type=int, default=ENSAYOS_OPTUNA)
    ap.add_argument("--gpu-boosting", action="store_true",
                    help="en el grupo 'todo', XGBoost y CatBoost en la GPU")
    ap.add_argument("--prueba-rapida", action="store_true")
    args = ap.parse_args()
    if args.prueba_rapida:
        args.reps, args.ensayos = 1, 5
        args.tamanos = args.tamanos or ("todo" if args.grupo == "todo" else "1000")

    carpeta = Path(args.carpeta)
    sufijo = "_prueba" if args.prueba_rapida else ""
    # Con --modelos, archivos propios: permite correr subconjuntos en sesiones simultáneas
    etiqueta = args.grupo + ("_" + args.modelos.replace(",", "_").replace(" ", "")
                             if args.modelos else "")
    f_log = open(carpeta / f"corrida_{etiqueta}{sufijo}.log", "a", encoding="utf-8")

    def log(*msg):
        linea = time.strftime("%Y-%m-%d %H:%M:%S ") + " ".join(str(m) for m in msg)
        print(linea, flush=True)
        f_log.write(linea + "\n")
        f_log.flush()

    # --- Entorno
    if args.grupo == "reajuste":
        import tensorflow as tf
        tf.config.set_visible_devices([], "GPU")  # la red Keras en CPU, como en el estudio
    import torch
    from importlib.metadata import version as pkg_version
    if not torch.cuda.is_available():
        sys.exit("No hay GPU. En Colab: Entorno de ejecución > Cambiar tipo de entorno > GPU.")
    if args.grupo in ("reajuste", "tabpfn35"):
        esperada = "2." if args.grupo == "reajuste" else "9."
        if not pkg_version("tabpfn").startswith(esperada):
            sys.exit(f"El grupo '{args.grupo}' necesita tabpfn {esperada}x y está instalada la "
                     f"{pkg_version('tabpfn')}. Ejecuta la celda de instalación correspondiente.")
    if args.grupo == "tabpfn35" and not (os.environ.get("TABPFN_TOKEN") or
                                         (Path.home() / ".cache" / "tabpfn" / "auth_token").exists()):
        sys.exit("Falta TABPFN_TOKEN (ver las instrucciones del cuaderno).")
    entorno = {"grupo": args.grupo, "python": sys.version, "plataforma": platform.platform(),
               "cpu": modelo_cpu(), "nucleos_logicos": os.cpu_count(),
               "gpu": torch.cuda.get_device_name(0),
               "memoria_gpu_gb": round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1),
               "ensayos_optuna": args.ensayos, "gpu_boosting": args.gpu_boosting}
    for paq in ["tabpfn", "torch", "scikit-learn", "xgboost", "lightgbm", "catboost", "optuna",
                "tensorflow", "numpy", "pandas", "scipy"]:
        try:
            entorno[paq] = pkg_version(paq)
        except Exception:
            entorno[paq] = "no instalado"
    if not args.prueba_rapida:
        (carpeta / f"entorno_{etiqueta}.json").write_text(json.dumps(entorno, indent=2),
                                                            encoding="utf-8")
    log("Entorno:", entorno)

    # --- Datos y particiones
    datos = np.load(carpeta / "datos_baf.npz", allow_pickle=False)
    df = ef.limpiar(pd.DataFrame(datos["valores"], columns=[str(c) for c in datos["columnas"]]))
    part = np.load(carpeta / "particiones.npz", allow_pickle=False)
    ref = json.loads((carpeta / "huellas.json").read_text(encoding="utf-8"))
    columnas = ref["columnas_predictoras"]
    Xv = df.loc[part["validacion"], columnas]
    yv = df.loc[part["validacion"], ef.OBJETIVO].to_numpy().astype(int)
    Xt = df.loc[part["prueba"], columnas]
    yt = df.loc[part["prueba"], ef.OBJETIVO].to_numpy().astype(int)
    pos50 = part["prueba_50k_pos"]
    assert len(yv) == ref["n_val"] and len(yt) == ref["n_test"]
    assert int(yt.sum()) == ref["fraudes_prueba"] and len(pos50) == ref["n_test_50k"]
    log(f"Prueba completa: {len(yt):,} solicitudes ({yt.sum()} fraudes); "
        f"validación {len(yv):,} ({yv.sum()} fraudes)")

    publicados = pd.read_csv(carpeta / "resultados_publicados.csv", dtype={"escenario": str})
    pub = {(r.escenario, r.variante, int(r.rep), r.modelo): r for r in publicados.itertuples()}

    ruta_csv = carpeta / f"resultados_{etiqueta}{sufijo}.csv"
    dir_punt = carpeta / "puntajes" / f"{args.grupo}{sufijo}"
    dir_punt.mkdir(parents=True, exist_ok=True)
    hechos, previos = set(), None
    if ruta_csv.exists():
        previos = pd.read_csv(ruta_csv, dtype={"escenario": str})
        hechos = set(zip(previos.escenario, previos.variante, previos.rep, previos.modelo))
        log(f"Reanudando: {len(hechos)} resultados ya guardados en {ruta_csv.name}")
    plan = [p for p in construir_plan(args) if p not in hechos]
    log(f"Pendientes: {len(plan)} ajustes ({args.grupo})")

    cache = {}
    t_inicio = time.perf_counter()
    for k, (tam, var, rep, mod) in enumerate(plan, 1):
        clave = f"{tam}_rep{rep}"
        clave_part = "todo_rep0" if tam == "todo" else clave
        info = ref["entrenamiento"][clave_part]
        semilla = 1000 + rep
        if clave_part not in cache:
            Xtr = df.loc[part["entrenamiento_" + clave_part], columnas]
            ytr = df.loc[part["entrenamiento_" + clave_part], ef.OBJETIVO].to_numpy().astype(int)
            assert len(ytr) == info["n"] and int(ytr.sum()) == info["fraudes"], clave
            prep = ef.preprocesador(columnas).fit(Xtr)
            Pt64 = prep.transform(Xt).astype(np.float64)
            h = huella(np.round(Pt64, 5))
            if h != info["huella_prueba"]:
                sys.exit(f"[{clave}] La matriz de prueba preprocesada NO coincide con la "
                         f"de referencia ({h} != {info['huella_prueba']}). No se ejecuta nada más.")
            cache = {clave_part: (prep.transform(Xtr).astype(np.float32), ytr,
                                  prep.transform(Xv).astype(np.float32), Pt64.astype(np.float32), h)}
        Ptr, ytr, Pv, Pt, h = cache[clave_part]

        # Hiperparámetros fijos: los publicados (reajuste) o los de Optuna en la rep. 0 ('todo')
        params_fijos = None
        fila_pub = pub.get((tam, var, rep, mod))
        if args.grupo == "reajuste" and var == "ajustado":
            params_fijos = fila_pub.hiperparametros
        if args.grupo == "todo" and var == "ajustado" and rep > 0:
            hechas = pd.read_csv(ruta_csv, dtype={"escenario": str}) if ruta_csv.exists() else None
            r0 = None if hechas is None else hechas[(hechas.modelo == mod) & (hechas.rep == 0) &
                                                     (hechas.variante == "ajustado")]
            if r0 is None or r0.empty:
                log(f"[{k}/{len(plan)}] {clave} {var} {mod}: falta la búsqueda de la rep. 0; se omite")
                continue
            params_fijos = json.loads(r0.hiperparametros.iloc[0])

        if mod in ef.FUNDACIONALES:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        try:
            s_val, s_te, modelo, tiempos, params, iteracion = correr(
                mod, var, semilla, Ptr, ytr, Pv, yv, Pt, args.grupo, args, params_fijos)
        except Exception as e:
            log(f"[{k}/{len(plan)}] {clave} {var} {mod}: ERROR {type(e).__name__}: {e}")
            (carpeta / f"errores_{etiqueta}.log").open("a", encoding="utf-8").write(
                f"{time.ctime()} {clave} {var} {mod}\n{traceback.format_exc()}\n")
            continue

        r = ef.metricas(yv, s_val, yt, s_te, ef.prediccion_defecto(mod, modelo, Pt, s_te))
        r50 = {f"{m}_50k": v for m, v in metricas_basicas(yt[pos50], s_te[pos50]).items()}
        # Comparación con lo publicado solo si el procedimiento es el mismo (en los boosting
        # ajustados, Optuna reemplaza la búsqueda publicada)
        mismo = args.grupo in ("reajuste", "tabpfn35") or (args.grupo == "boosting" and var == "defecto")
        pr_pub = fila_pub.pr_auc if (fila_pub is not None and mismo) else np.nan
        fila = {"escenario": tam, "variante": var, "rep": rep, "modelo": mod, "semilla": semilla,
                "n_entrenamiento": len(ytr), "fraudes_entrenamiento": int(ytr.sum()),
                "n_prueba": len(yt), "prevalencia_test": float(yt.mean()), **r, **r50,
                "pr_auc_publicado_50k": pr_pub, **tiempos, "hiperparametros": params,
                "mejor_iteracion": iteracion,
                "dispositivo": "gpu" if (mod in ef.FUNDACIONALES or
                                         (args.gpu_boosting and args.grupo == "todo"
                                          and mod in ("XGBoost", "CatBoost"))) else "cpu",
                "memoria_gpu_pico_gb": (torch.cuda.max_memory_allocated() / 1e9
                                        if mod in ef.FUNDACIONALES else np.nan),
                "huella_prueba": h, "grupo": args.grupo}
        ef.agregar_fila(ruta_csv, fila)
        nombre = f"{mod.replace(' ', '_')}__{var}__{clave}.npz"
        np.savez_compressed(dir_punt / nombre, s_te=s_te.astype(np.float32),
                            s_val=s_val.astype(np.float32))
        busq = "" if np.isnan(tiempos["t_busqueda_s"]) else f", búsqueda {tiempos['t_busqueda_s'] / 60:.1f} min"
        comp = "" if np.isnan(pr_pub) else f" | 50k {r50['pr_auc_50k']:.4f} (publicado {pr_pub:.4f})"
        log(f"[{k}/{len(plan)}] {clave} {var} {mod}: PR-AUC {r['pr_auc']:.4f}, "
            f"ROC-AUC {r['roc_auc']:.4f}, recall@5%FPR {r['recall_fpr5_test']:.4f}{comp} | "
            f"ajuste {tiempos['t_ajuste_s']:.1f} s{busq}, predicción {tiempos['t_prediccion_s']:.1f} s | "
            f"{(time.perf_counter() - t_inicio) / 60:.0f} min transcurridos")
    log("Terminado.")


if __name__ == "__main__":
    main()
