import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),   # ventana para media/desv del log-cociente
    "entry_z": (1.0, 3.0, "float"), # umbral de z-score para abrir el spread
    "exit_z": (0.1, 1.0, "float"),  # umbral de z-score para cerrar el spread
    "hold_max": (5, 60, "int"),     # barras máximas en posición (4h -> hasta ~10 días)
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max):
    # df_a = eurusd, df_b = usdchf
    close_a = df_a["close"]
    close_b = df_b["close"].reindex(close_a.index)

    log_ratio = np.log(close_a / close_b)

    mean = log_ratio.rolling(lookback, min_periods=lookback).mean()
    std = log_ratio.rolling(lookback, min_periods=lookback).std(ddof=0)

    z = (log_ratio - mean) / std

    # Filtro de "no-ruido": la desv. actual debe superar su propia mediana
    # histórica reciente (ventana de 4*lookback), usando solo datos pasados.
    std_median = std.rolling(lookback * 4, min_periods=lookback).median()
    vol_ok = std > std_median

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "mean": mean,
            "std": std,
            "z": z,
            "std_median": std_median,
            "vol_ok": vol_ok.astype(bool),
        },
        index=close_a.index,
    )
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max)

    z = ind["z"]
    vol_ok = ind["vol_ok"].fillna(False)
    valid = z.notna() & vol_ok

    long_entry_raw = (valid & (z < -entry_z)).to_numpy()
    short_entry_raw = (valid & (z > entry_z)).to_numpy()
    exit_raw = (z.notna() & (z.abs() < exit_z)).to_numpy()

    n = len(z)
    entries_long = np.zeros(n, dtype=bool)
    exits_long = np.zeros(n, dtype=bool)
    entries_short = np.zeros(n, dtype=bool)
    exits_short = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_held = 0

    for i in range(n):
        if position == 0:
            if long_entry_raw[i]:
                entries_long[i] = True
                position = 1
                bars_held = 0
            elif short_entry_raw[i]:
                entries_short[i] = True
                position = -1
                bars_held = 0
        elif position == 1:
            bars_held += 1
            if exit_raw[i] or bars_held >= hold_max:
                exits_long[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if exit_raw[i] or bars_held >= hold_max:
                exits_short[i] = True
                position = 0
                bars_held = 0

    idx = ind.index
    return (
        pd.Series(entries_long, index=idx),
        pd.Series(exits_long, index=idx),
        pd.Series(entries_short, index=idx),
        pd.Series(exits_short, index=idx),
    )