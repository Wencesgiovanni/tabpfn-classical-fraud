"""Análisis del estudio ampliado (prueba completa, LightGBM, CatBoost, Optuna, todas las filas).

Lee resultados_colab/ampliado/resultados_{reajuste,boosting,todo,tabpfn35}.csv y, si existe,
resultados_finales/ampliado/bootstrap_pareado.csv (bootstrap_pareado.py), y escribe en
resultados_finales/ampliado/:
  resumen_ampliado.csv        media, IC 95 % (t de Student), desviación estándar, mínimo y máximo
                              de cada método, tamaño y métrica sobre las 10 repeticiones
  wilcoxon_holm_ampliado_v2.csv  lo mismo con TabPFN v2 como referencia (hasta 10,000 filas)
  optuna_vs_busqueda_50k.csv  PR-AUC en la submuestra de 50,000 de los boosting con Optuna y del
                              XGBoost ajustado con la búsqueda aleatoria publicada
  submuestra_50k_percentil.csv  percentil de la submuestra fija de 50,000 entre 300 submuestras
                              estratificadas aleatorias del mismo tamaño (tres modelos)
  wilcoxon_holm_ampliado.csv  TabPFN-3.5 frente a cada otro método del mismo tamaño: victorias y
                              prueba de rangos con signo de Wilcoxon bilateral pareada por repetición,
                              con Holm dentro de cada (tamaño, métrica) sobre las mismas comparaciones
                              que el bootstrap. 'todo' no se incluye: sus repeticiones solo cambian
                              la semilla del modelo y no se emparejan con las de TabPFN-3.5.
  concordancia_50k.csv        para cada tamaño, correlación de Spearman entre las medias de PR-AUC
                              en la submuestra de 50,000 y en la prueba completa (mismos ajustes), y
                              rango de la diferencia completa - 50k
  reproduccion_50k.csv        diferencia entre el PR-AUC en la submuestra de 50,000 y el publicado
  tabla_ampliado.tex          tabla de PR-AUC y recall al 5 % de FPR
  tabla_bootstrap.tex         bootstrap pareado de TabPFN-3.5 frente a los boosting
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, t, wilcoxon

ESCENARIOS = ["1000", "2500", "5000", "10000", "completo", "todo"]
METRICAS = ["pr_auc", "roc_auc", "recall_fpr5_test"]
REF = ("TabPFN-3.5", "defecto")
NOMBRES = {"TabPFN-3.5": "TabPFN-3.5", "TabPFN": "TabPFN~v2", "XGBoost": "XGBoost",
           "LightGBM": "LightGBM", "CatBoost": "CatBoost", "Logistic L1": "Logistic $L_1$",
           "SVM lineal": "Linear SVM", "Ridge": "Ridge", "Random Forest": "Random Forest",
           "MLP sklearn": "MLP", "Red Keras": "Keras NN"}


def cargar(carpeta):
    d = pd.concat([pd.read_csv(carpeta / f"resultados_{g}.csv", dtype={"escenario": str})
                   for g in ["reajuste", "boosting", "todo", "tabpfn35"]], ignore_index=True)
    dup = d.duplicated(["escenario", "variante", "rep", "modelo"]).sum()
    assert dup == 0, f"{dup} filas duplicadas"
    n = d.groupby(["escenario", "modelo", "variante"]).size()
    assert (n == 10).all(), n[n != 10]
    return d


def ic95(x):
    return t.ppf(0.975, len(x) - 1) * np.std(x, ddof=1) / np.sqrt(len(x))


def resumen(d):
    filas = []
    for (e, m, v), g in d.groupby(["escenario", "modelo", "variante"]):
        for met in METRICAS:
            x = g.sort_values("rep")[met].to_numpy()
            filas.append({"escenario": e, "modelo": m, "variante": v, "metrica": met,
                          "media": x.mean(), "ic95": ic95(x), "de": x.std(ddof=1),
                          "minimo": x.min(), "maximo": x.max()})
    return pd.DataFrame(filas)


def holm(p):
    p = np.asarray(p, dtype=float)
    aj, acum = np.empty_like(p), 0.0
    for k, i in enumerate(np.argsort(p)):
        acum = max(acum, (len(p) - k) * p[i])
        aj[i] = min(1.0, acum)
    return aj


def pruebas(d, REF=REF):
    filas = []
    for e in ESCENARIOS[:-1]:
        x = d[d.escenario == e]
        ref = x[(x.modelo == REF[0]) & (x.variante == REF[1])].sort_values("rep")
        if ref.empty:
            continue
        otros = sorted({(m, v) for m, v in zip(x.modelo, x.variante)} - {REF})
        for met in METRICAS:
            bloque = []
            for m, v in otros:
                o = x[(x.modelo == m) & (x.variante == v)].sort_values("rep")
                assert (o.rep.to_numpy() == ref.rep.to_numpy()).all()
                a, b = ref[met].to_numpy(), o[met].to_numpy()
                p = wilcoxon(a, b, alternative="two-sided").pvalue if np.any(a != b) else 1.0
                bloque.append({"escenario": e, "metrica": met, "referencia": REF[0],
                               "modelo": m, "variante": v,
                               "victorias_referencia": int((a > b).sum()),
                               "diferencia_media": (a - b).mean(), "p": p})
            for f, pa in zip(bloque, holm([f["p"] for f in bloque])):
                f["p_holm"] = pa
            filas += bloque
    return pd.DataFrame(filas)


def concordancia(d):
    filas = []
    for e in ESCENARIOS[:-1]:
        g = d[d.escenario == e].groupby(["modelo", "variante"])[["pr_auc", "pr_auc_50k"]].mean()
        dif = g.pr_auc - g.pr_auc_50k
        filas.append({"escenario": e, "metodos": len(g),
                      "spearman": spearmanr(g.pr_auc, g.pr_auc_50k)[0],
                      "dif_min": dif.min(), "dif_max": dif.max()})
    return pd.DataFrame(filas)


def reproduccion(d):
    x = d.dropna(subset=["pr_auc_publicado_50k"]).copy()
    x["dif_abs"] = (x.pr_auc_50k - x.pr_auc_publicado_50k).abs()
    return (x.groupby(["modelo", "variante"]).dif_abs.agg(["count", "max", "mean"])
            .reset_index())


def submuestras(puntajes, etiquetas, n_sub=300, semilla=0):
    """Percentil de la submuestra fija de 50,000 entre submuestras estratificadas aleatorias del
    mismo tamaño (702 fraudes), para tres modelos con el conjunto submuestreado completo (rep. 0)."""
    from sklearn.metrics import average_precision_score
    e = np.load(etiquetas)
    y, p50 = e["y"].astype(int), e["prueba_50k_pos"]
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    n_pos, n_neg = int(y[p50].sum()), len(p50) - int(y[p50].sum())
    rng = np.random.default_rng(semilla)
    idx = [np.r_[rng.choice(pos, n_pos, replace=False), rng.choice(neg, n_neg, replace=False)]
           for _ in range(n_sub)]
    filas = []
    for grupo, archivo in [("tabpfn35", "TabPFN-3.5__defecto__completo_rep0.npz"),
                           ("boosting", "XGBoost__ajustado__completo_rep0.npz"),
                           ("reajuste", "Logistic_L1__defecto__completo_rep0.npz")]:
        s = np.load(Path(puntajes) / grupo / archivo)["s_te"]
        fija = average_precision_score(y[p50], s[p50])
        v = np.array([average_precision_score(y[i], s[i]) for i in idx])
        filas.append({"archivo": archivo, "pr_auc_completa": average_precision_score(y, s),
                      "pr_auc_submuestra_fija": fija, "media_submuestras": v.mean(),
                      "de_submuestras": v.std(ddof=1), "fraccion_menor_o_igual": (v <= fija).mean()})
    return pd.DataFrame(filas)


def optuna_vs_busqueda(d):
    """PR-AUC en la submuestra de 50,000: boosting con Optuna frente al XGBoost ajustado con la
    búsqueda aleatoria publicada (resultados_publicados.csv)."""
    filas = []
    for e in ESCENARIOS[:-1]:
        x = d[(d.escenario == e) & (d.variante == "ajustado") &
              d.modelo.isin(["XGBoost", "LightGBM", "CatBoost"])]
        for m, g in x.groupby("modelo"):
            filas.append({"escenario": e, "modelo": m, "pr_auc_50k_optuna": g.pr_auc_50k.mean()})
    return pd.DataFrame(filas)


def fmt(m, ic, dec=4):
    return f"${m:.{dec}f} \\pm {ic:.{dec}f}$"


def tabla(res):
    """Filas: métodos; columnas: tamaños. Paneles: PR-AUC y recall al 5 % de FPR."""
    metodos = [("TabPFN-3.5", "defecto", "TabPFN-3.5"), ("TabPFN", "defecto", "TabPFN~v2")]
    for v, et in [("ajustado", "Optuna"), ("defecto", "default")]:
        metodos += [(m, v, f"{m} ({et})") for m in ["XGBoost", "LightGBM", "CatBoost"]]
    cols = ESCENARIOS
    lineas = [r"\begin{tabular}{l" + "c" * len(cols) + "}", r"\toprule",
              r"Method & 1{,}000 & 2{,}500 & 5{,}000 & 10{,}000 & 67{,}400 & 675{,}666 (all) \\",
              r"\midrule"]
    for met, titulo in [("pr_auc", "(a) PR-AUC"), ("recall_fpr5_test", "(b) Recall at 5\\% FPR")]:
        lineas.append(rf"\multicolumn{{{len(cols) + 1}}}{{l}}{{\emph{{{titulo}}}}} \\")
        r = res[res.metrica == met]
        mejor = {e: r[r.escenario == e].media.max() for e in cols}
        for m, v, et in metodos:
            celdas = []
            for e in cols:
                f = r[(r.escenario == e) & (r.modelo == m) & (r.variante == v)]
                if f.empty:
                    celdas.append("---")
                    continue
                c = fmt(f.media.iloc[0], f.ic95.iloc[0])
                if np.isclose(f.media.iloc[0], mejor[e]):
                    c = c.replace("$", "").join(["$\\mathbf{", "}$"])
                celdas.append(c)
            lineas.append(f"{et} & " + " & ".join(celdas) + r" \\")
        lineas.append(r"\midrule" if met == "pr_auc" else r"\bottomrule")
    lineas.append(r"\end{tabular}")
    return "\n".join(lineas) + "\n"


def tabla_bootstrap(b):
    """TabPFN-3.5 menos cada boosting ajustado con Optuna: diferencia, IC 95 % y p de Holm."""
    lineas = [r"\begin{tabular}{l l c c c}", r"\toprule",
              r"Rows & vs. & PR-AUC & ROC-AUC & Recall@5\%FPR \\", r"\midrule"]
    etiquetas = {"1000": "1{,}000", "2500": "2{,}500", "5000": "5{,}000", "10000": "10{,}000",
                 "completo": "67{,}400", "todo": "675{,}666$^{*}$"}
    for e in ESCENARIOS:
        for i, m in enumerate(["XGBoost", "LightGBM", "CatBoost"]):
            celdas = []
            for met in METRICAS:
                f = b[(b.escenario == e) & (b.metrica == met) & (b.modelo == m) &
                      (b.variante == "ajustado")].iloc[0]
                p = f.p_holm
                ptxt = f"{p:.3f}" if p >= 0.001 else "<0.001"
                celdas.append(f"${f.diferencia:+.4f}$ [{f.ic95_inf:+.4f}, {f.ic95_sup:+.4f}] ({ptxt})")
            lineas.append(f"{etiquetas[e] if i == 0 else ''} & {m} & " + " & ".join(celdas) + r" \\")
        lineas.append(r"\midrule" if e != "todo" else r"\bottomrule")
    lineas.append(r"\end{tabular}")
    return "\n".join(lineas) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resultados", default="resultados_colab/ampliado")
    ap.add_argument("--salida", default="resultados_finales/ampliado")
    ap.add_argument("--paquete", default="paquete_colab/ampliado",
                    help="carpeta con resultados_publicados.csv, etiquetas_prueba.npz y puntajes/")
    args = ap.parse_args()
    salida = Path(args.salida)
    salida.mkdir(parents=True, exist_ok=True)

    d = cargar(Path(args.resultados))
    res = resumen(d)
    res.to_csv(salida / "resumen_ampliado.csv", index=False)
    w = pruebas(d)
    w.to_csv(salida / "wilcoxon_holm_ampliado.csv", index=False)
    # TabPFN v2 como referencia (hasta 10,000 filas), como en el estudio principal
    w2 = pruebas(d, ("TabPFN", "defecto"))
    w2.to_csv(salida / "wilcoxon_holm_ampliado_v2.csv", index=False)
    print(w2[w2.modelo.isin(["XGBoost", "LightGBM", "CatBoost", "TabPFN-3.5"]) &
             (w2.variante == "ajustado") | (w2.modelo == "TabPFN-3.5")]
          .round(4).to_string(index=False))
    c = concordancia(d)
    c.to_csv(salida / "concordancia_50k.csv", index=False)
    r = reproduccion(d)
    r.to_csv(salida / "reproduccion_50k.csv", index=False)
    (salida / "tabla_ampliado.tex").write_text(tabla(res), encoding="utf-8")
    print(c.round(4).to_string(index=False))
    print(r.round(6).to_string(index=False))
    o = optuna_vs_busqueda(d)
    pub = pd.read_csv(Path(args.paquete) / "resultados_publicados.csv", dtype={"escenario": str})
    xgb = (pub[(pub.modelo == "XGBoost") & (pub.variante == "ajustado")]
           .groupby("escenario").pr_auc.mean().rename("pr_auc_50k_xgb_busqueda_publicada"))
    o = o.merge(xgb, left_on="escenario", right_index=True, how="left")
    o.to_csv(salida / "optuna_vs_busqueda_50k.csv", index=False)
    print(o.round(4).to_string(index=False))
    if (Path(args.paquete) / "puntajes").exists():
        sm = submuestras(Path(args.paquete) / "puntajes", Path(args.paquete) / "etiquetas_prueba.npz")
        sm.to_csv(salida / "submuestra_50k_percentil.csv", index=False)
        print(sm.round(4).to_string(index=False))

    rb = salida / "bootstrap_pareado.csv"
    if rb.exists():
        b = pd.read_csv(rb, dtype={"escenario": str, "escenario_referencia": str})
        (salida / "tabla_bootstrap.tex").write_text(tabla_bootstrap(b), encoding="utf-8")
        print("Tabla del bootstrap escrita")
    else:
        print("Aún no existe", rb)


if __name__ == "__main__":
    main()
