import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_larga": (50, 300, "int"),
    "n_pull": (5, 40, "int"),
    "pull_min": (0.003, 0.02, "float"),
    "pull_max": (0.02, 0.08, "float"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, n_larga, n_pull, pull_min, pull_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma_larga = close.rolling(n_larga, min_periods=n_larga).mean()

    # máximo del high de las n_pull barras cerradas previas (excluye la barra actual)
    max_n = high.shift(1).rolling(n_pull, min_periods=n_pull).max()

    retroceso = (max_n - close) / max_n

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    out = pd.DataFrame(index=df.index)
    out["ma_larga"] = ma_larga
    out["max_n"] = max_n
    out["retroceso"] = retroceso
    out["pos_en_rango"] = pos_en_rango
    return out


def generate_signals(df, n_larga, n_pull, pull_min, pull_max, hold_max):
    close = df["close"]
    ind = indicators(df, n_larga, n_pull, pull_min, pull_max, hold_max)

    ma_larga = ind["ma_larga"]
    max_n = ind["max_n"]
    retroceso = ind["retroceso"]
    pos_en_rango = ind["pos_en_rango"]

    cond_tendencia = close > ma_larga
    cond_pull_min = retroceso > pull_min
    cond_pull_max = retroceso < pull_max
    cond_no_minimo = pos_en_rango > (1.0 / 3.0)

    entries = (
        cond_tendencia
        & cond_pull_min
        & cond_pull_max
        & cond_no_minimo
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_max_n = np.nan

    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    ma_arr = ma_larga.to_numpy()

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            salida = False
            if not np.isnan(entry_max_n) and close_arr[i] >= entry_max_n:
                salida = True
            elif not np.isnan(ma_arr[i]) and close_arr[i] < ma_arr[i]:
                salida = True
            elif bars_held >= hold_max:
                salida = True

            if salida:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_max_n = np.nan
                # permitir reentrada en la misma barra si vuelve a cumplirse
                if entries_arr[i]:
                    in_position = True
                    entry_idx = i
                    entry_max_n = max_n.iloc[i]
            continue

        if entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_max_n = max_n.iloc[i]

    return entries, exits