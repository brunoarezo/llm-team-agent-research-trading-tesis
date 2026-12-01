import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "z_stop": (3.0, 6.0, "float"),
    "H": (10, 200, "int"),
}


def indicators(df_a, df_b, ventana, z_in, z_out, z_stop, H):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])

    spread = log_a - log_b
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    desv_segura = desv.replace(0, np.nan)
    zscore = (spread - media) / desv_segura

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "zscore": zscore,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, z_stop, H):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, z_stop, H)
    z = ind["zscore"].values
    n = len(z)

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    state = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    entry_idx = -1

    for t in range(n):
        zt = z[t]
        if np.isnan(zt):
            continue

        if state == 0:
            if zt < -z_in:
                entradas_largo[t] = True
                state = 1
                entry_idx = t
            elif zt > z_in:
                entradas_corto[t] = True
                state = -1
                entry_idx = t

        elif state == 1:
            bars_held = t - entry_idx
            if (zt >= -z_out) or (zt < -z_stop) or (bars_held >= H):
                salidas_largo[t] = True
                state = 0
                entry_idx = -1

        elif state == -1:
            bars_held = t - entry_idx
            if (zt <= z_out) or (zt > z_stop) or (bars_held >= H):
                salidas_corto[t] = True
                state = 0
                entry_idx = -1

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx, name="entradas_largo"),
        pd.Series(salidas_largo, index=idx, name="salidas_largo"),
        pd.Series(entradas_corto, index=idx, name="entradas_corto"),
        pd.Series(salidas_corto, index=idx, name="salidas_corto"),
    )