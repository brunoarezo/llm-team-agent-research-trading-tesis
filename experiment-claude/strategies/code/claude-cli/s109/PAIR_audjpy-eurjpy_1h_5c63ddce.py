import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
    "vol_pct": (5.0, 50.0, "float"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_pct):
    # Alinear ambos marcos por índice común (sin usar información futura,
    # solo intersección de fechas ya cerradas).
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx).astype(float)
    close_b = df_b["close"].reindex(idx).astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Spread en log-precio entre las dos patas (A frente a B).
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std()

    z = (spread - media) / desv

    # Percentil (causal, solo con datos pasados) de la desviación típica
    # sobre los últimos 500 valores: filtra regímenes de puro ruido de tick.
    q = min(max(vol_pct / 100.0, 0.0), 1.0)
    desv_umbral = desv.rolling(window=500, min_periods=ventana).quantile(q)

    vol_ok = desv > desv_umbral

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "desv_umbral": desv_umbral,
            "vol_ok": vol_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_pct):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_pct)
    idx = ind.index

    z = ind["z"].to_numpy()
    vol_ok = ind["vol_ok"].to_numpy(dtype=bool)

    n = len(idx)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    entry_bar = -1

    for i in range(n):
        zi = z[i]
        vi = vol_ok[i]

        if np.isnan(zi):
            continue

        if position == 0:
            if vi and zi < -entry_z:
                position = 1
                entry_bar = i
                entries_long[i] = True
            elif vi and zi > entry_z:
                position = -1
                entry_bar = i
                entries_short[i] = True

        elif position == 1:
            barras_en_pos = i - entry_bar
            if (abs(zi) < exit_z) or (barras_en_pos >= hold_max):
                exits_long[i] = True
                position = 0
                entry_bar = -1

        elif position == -1:
            barras_en_pos = i - entry_bar
            if (abs(zi) < exit_z) or (barras_en_pos >= hold_max):
                exits_short[i] = True
                position = 0
                entry_bar = -1

    entradas_largo = pd.Series(entries_long, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(exits_long, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entries_short, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(exits_short, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto