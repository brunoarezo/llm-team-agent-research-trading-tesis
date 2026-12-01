import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 300, "int"),
    "p_entrada": (5.0, 25.0, "float"),
    "p_stop": (1.0, 10.0, "float"),
    "max_hold": (10, 60, "int"),
}


def indicators(df_a, df_b, ventana, p_entrada, p_stop, max_hold):
    d = df_a["close"] - df_b["close"]

    pct_rank = d.rolling(window=ventana).apply(
        lambda x: (x <= x[-1]).mean() * 100.0, raw=True
    )

    out = pd.DataFrame(index=d.index)
    out["d"] = d
    out["pct_rank"] = pct_rank
    out["p_bajo"] = p_entrada
    out["p_alto"] = 100.0 - p_entrada
    out["p_stop_bajo"] = p_stop
    out["p_stop_alto"] = 100.0 - p_stop
    out["p_mediana"] = 50.0
    return out


def generate_signals(df_a, df_b, ventana, p_entrada, p_stop, max_hold):
    ind = indicators(df_a, df_b, ventana, p_entrada, p_stop, max_hold)
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    pct = ind["pct_rank"].values
    p_alto = 100.0 - p_entrada
    stop_bajo = p_stop
    stop_alto = 100.0 - p_stop

    pos = 0
    entry_i = -1

    for i in range(n):
        val = pct[i]
        if np.isnan(val):
            continue

        if pos == 0:
            if val <= p_entrada:
                entradas_largo.iloc[i] = True
                pos = 1
                entry_i = i
            elif val >= p_alto:
                entradas_corto.iloc[i] = True
                pos = -1
                entry_i = i
        else:
            bars_held = i - entry_i
            exit_now = False

            if pos == 1:
                if val >= 50.0 or val <= stop_bajo:
                    exit_now = True
            else:
                if val <= 50.0 or val >= stop_alto:
                    exit_now = True

            if not exit_now and bars_held >= max_hold:
                exit_now = True

            if exit_now:
                if pos == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                pos = 0
                entry_i = -1

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto