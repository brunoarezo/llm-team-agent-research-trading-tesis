import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.5, "float"),
    "n_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, n_max):
    # df_a = eurusd, df_b = usdchf
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Residuo del bloque dolar-Europa: largo eurusd + largo usdchf
    spread = log_a + log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    desviacion_segura = desviacion.replace(0.0, np.nan)

    z = (spread - media) / desviacion_segura
    z_prev = z.shift(1)

    df = pd.DataFrame(
        {
            "log_eurusd": log_a,
            "log_usdchf": log_b,
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "z_prev": z_prev,
        },
        index=idx,
    )
    return df


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, n_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, n_max)
    z = ind["z"]
    z_prev = ind["z_prev"]
    idx = z.index
    n = len(idx)

    # Residuo dejo de ampliarse (giro), causal: compara z[t] con z[t-1] ya cerrada
    long_cond_raw = (z < -umbral_z) & (z >= z_prev)
    short_cond_raw = (z > umbral_z) & (z <= z_prev)

    z_vals = z.values
    long_cond_vals = long_cond_raw.values
    short_cond_vals = short_cond_raw.values

    el = np.zeros(n, dtype=bool)
    xl = np.zeros(n, dtype=bool)
    es = np.zeros(n, dtype=bool)
    xs = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for t in range(n):
        zt = z_vals[t]
        if np.isnan(zt):
            continue

        if position == 0:
            if long_cond_vals[t] and not short_cond_vals[t]:
                el[t] = True
                position = 1
                bars_in_trade = 0
            elif short_cond_vals[t] and not long_cond_vals[t]:
                es[t] = True
                position = -1
                bars_in_trade = 0

        elif position == 1:
            bars_in_trade += 1
            if abs(zt) < umbral_salida or bars_in_trade >= n_max:
                xl[t] = True
                position = 0
                bars_in_trade = 0

        elif position == -1:
            bars_in_trade += 1
            if abs(zt) < umbral_salida or bars_in_trade >= n_max:
                xs[t] = True
                position = 0
                bars_in_trade = 0

    entries_long = pd.Series(el, index=idx).reindex(df_a.index, fill_value=False)
    exits_long = pd.Series(xl, index=idx).reindex(df_a.index, fill_value=False)
    entries_short = pd.Series(es, index=idx).reindex(df_a.index, fill_value=False)
    exits_short = pd.Series(xs, index=idx).reindex(df_a.index, fill_value=False)

    return entries_long, exits_long, entries_short, exits_short