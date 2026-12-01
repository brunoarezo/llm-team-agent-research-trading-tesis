import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (50, 300, "int"),        # ventana para media/desv del log-cociente
    "z_entry": (1.0, 3.0, "float"),      # umbral de entrada en |z|
    "z_exit": (0.1, 1.2, "float"),       # umbral de salida en |z|
    "hold_max": (10, 300, "int"),        # barras máximas en la operación
    "vol_lookback": (200, 1000, "int"),  # ventana para la mediana de la desviación (filtro económico)
}


def indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_lookback):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].astype(float)

    # log-cociente xauusd/xagusd, alineado por índice, sin usar información futura
    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = (log_a - log_b).reindex(df_a.index)

    mean = spread.rolling(window=lookback, min_periods=lookback).mean()
    std = spread.rolling(window=lookback, min_periods=lookback).std(ddof=0)

    z = (spread - mean) / std

    # mediana histórica (solo pasado) de la desviación, para el filtro de amplitud
    vol_median = std.rolling(window=vol_lookback, min_periods=vol_lookback).median()
    vol_ok = (std > vol_median).astype(float)

    out = pd.DataFrame(
        {
            "spread": spread,
            "mean": mean,
            "std": std,
            "z": z,
            "vol_median": vol_median,
            "vol_ok": vol_ok,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_lookback):
    ind = indicators(df_a, df_b, lookback, z_entry, z_exit, hold_max, vol_lookback)

    z_vals = ind["z"].to_numpy(copy=True)
    vol_ok_vals = ind["vol_ok"].to_numpy(copy=True)
    n = len(z_vals)

    entries_long = [False] * n
    exits_long = [False] * n
    entries_short = [False] * n
    exits_short = [False] * n

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for i in range(n):
        zi = z_vals[i]
        ok = vol_ok_vals[i]

        if np.isnan(zi) or np.isnan(ok):
            if position != 0:
                bars_in_trade += 1
                if bars_in_trade >= hold_max:
                    if position == 1:
                        exits_long[i] = True
                    else:
                        exits_short[i] = True
                    position = 0
                    bars_in_trade = 0
            continue

        if position == 0:
            if ok > 0.5 and zi <= -z_entry:
                entries_long[i] = True
                position = 1
                bars_in_trade = 0
            elif ok > 0.5 and zi >= z_entry:
                entries_short[i] = True
                position = -1
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            should_exit = (abs(zi) <= z_exit) or (bars_in_trade >= hold_max)
            if should_exit:
                if position == 1:
                    exits_long[i] = True
                else:
                    exits_short[i] = True
                position = 0
                bars_in_trade = 0

    idx = ind.index
    entries_long = pd.Series(entries_long, index=idx, dtype=bool)
    exits_long = pd.Series(exits_long, index=idx, dtype=bool)
    entries_short = pd.Series(entries_short, index=idx, dtype=bool)
    exits_short = pd.Series(exits_short, index=idx, dtype=bool)

    return entries_long, exits_long, entries_short, exits_short