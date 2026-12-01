import pandas as pd
import numpy as np

PARAM_SPACE = {
    "z_win": (10, 60, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "hold_max": (24, 300, "int"),
}


def indicators(df_a, df_b, z_win, z_in, z_out, z_stop, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    # Spread en logaritmos, beta fija = 1.0 (mismo producto, misma unidad)
    spread = log_a - log_b

    mean_spread = spread.rolling(window=z_win, min_periods=z_win).mean()
    std_spread = spread.rolling(window=z_win, min_periods=z_win).std()

    # z-score crudo del spread; se desplaza una barra completa para operar
    # solo con información ya cerrada (media, desviación y spread previos)
    zscore_raw = (spread - mean_spread) / std_spread
    zscore = zscore_raw.shift(1)

    # Filtro de régimen: la volatilidad del spread no debe estar en la cola
    # alta de sus últimos 500 valores (percentil 90 fijo). Si lo está, el
    # anclaje logístico Brent-WTI se ha roto y no conviene apostar a reversión.
    std_shifted = std_spread.shift(1)
    vol_quantile = std_shifted.rolling(window=500, min_periods=z_win).quantile(0.90)
    vol_ok = std_shifted <= vol_quantile

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["mean_spread"] = mean_spread
    out["std_spread"] = std_spread
    out["zscore"] = zscore
    out["vol_quantile"] = vol_quantile
    out["vol_ok"] = vol_ok
    return out


def generate_signals(df_a, df_b, z_win, z_in, z_out, z_stop, hold_max):
    ind = indicators(df_a, df_b, z_win, z_in, z_out, z_stop, hold_max)
    idx = ind.index

    z = ind["zscore"].to_numpy()
    vol_ok = ind["vol_ok"].to_numpy()

    n = len(idx)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        zi = z[i]
        vi = vol_ok[i]
        valid = not np.isnan(zi) and bool(vi)

        if position == 0:
            if valid and zi < -z_in:
                entries_long[i] = True
                position = 1
                bars_held = 0
            elif valid and zi > z_in:
                entries_short[i] = True
                position = -1
                bars_held = 0

        elif position == 1:
            bars_held += 1
            if np.isnan(zi):
                continue
            az = abs(zi)
            if az < z_out or az > z_stop or bars_held >= hold_max:
                exits_long[i] = True
                position = 0
                bars_held = 0

        elif position == -1:
            bars_held += 1
            if np.isnan(zi):
                continue
            az = abs(zi)
            if az < z_out or az > z_stop or bars_held >= hold_max:
                exits_short[i] = True
                position = 0
                bars_held = 0

    entries_long = pd.Series(entries_long, index=idx, name="entries_long")
    exits_long = pd.Series(exits_long, index=idx, name="exits_long")
    entries_short = pd.Series(entries_short, index=idx, name="entries_short")
    exits_short = pd.Series(exits_short, index=idx, name="exits_short")

    return entries_long, exits_long, entries_short, exits_short