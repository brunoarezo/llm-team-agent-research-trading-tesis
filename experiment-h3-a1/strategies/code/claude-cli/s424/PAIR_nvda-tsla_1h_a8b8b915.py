import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (20, 300, "int"),
    "entry_z": (1.0, 4.0, "float"),
    "exit_z": (0.0, 1.0, "float"),
    "max_hold": (3, 40, "int"),
}


def _zscore(df_a, df_b, lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    mean = spread.rolling(window=lookback, min_periods=lookback).mean()
    std = spread.rolling(window=lookback, min_periods=lookback).std()
    std_safe = std.replace(0.0, np.nan)
    z = (spread - mean) / std_safe
    return spread, mean, std, z


def _first_bar_of_session(index):
    # True cuando la fecha (día) difiere de la barra anterior (o es la primera fila).
    # Se usa comparación de valores de fecha (sin desplazar el índice) para no
    # depender de una frecuencia regular, lo que evita NullFrequencyError.
    dates = pd.Series(index.date, index=index)
    prev_dates = dates.shift(1)
    is_first = prev_dates.isna() | (dates.values != prev_dates.values)
    return pd.Series(is_first, index=index)


def indicators(df_a, df_b, lookback, entry_z, exit_z, max_hold):
    spread, mean, std, z = _zscore(df_a, df_b, lookback)
    first_bar = _first_bar_of_session(df_a.index)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = z
    out["is_first_bar_session"] = first_bar
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, max_hold):
    spread, mean, std, z = _zscore(df_a, df_b, lookback)
    first_bar = _first_bar_of_session(df_a.index)

    n = len(z)
    idx = df_a.index

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    first_vals = first_bar.to_numpy()

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for i in range(n):
        zv = z_vals[i]
        valid = not np.isnan(zv)
        is_first = bool(first_vals[i])

        if position == 0:
            if valid and not is_first:
                if zv < -entry_z:
                    entries_long.iloc[i] = True
                    position = 1
                    bars_in_trade = 0
                elif zv > entry_z:
                    entries_short.iloc[i] = True
                    position = -1
                    bars_in_trade = 0
        else:
            bars_in_trade += 1
            should_exit = False
            if valid and abs(zv) < exit_z:
                should_exit = True
            elif bars_in_trade >= max_hold:
                should_exit = True

            if should_exit:
                if position == 1:
                    exits_long.iloc[i] = True
                else:
                    exits_short.iloc[i] = True
                position = 0
                bars_in_trade = 0

    return entries_long, exits_long, entries_short, exits_short