import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (14, 18, "int"),
    "exit_hour": (6, 10, "int"),
    "trend_n": (3, 15, "int"),
    "mult_rango": (1.0, 3.0, "float"),
    "atr_n": (5, 30, "int"),
}


def indicators(df, entry_hour, exit_hour, trend_n, mult_rango, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Retorno acumulado de las últimas trend_n barras ya cerradas
    # (usa el cierre de hace trend_n barras respecto al cierre de la barra anterior,
    # de modo que en la barra actual solo se usa información ya cerrada)
    trend_return = prev_close / close.shift(1 + trend_n) - 1.0

    # Rango verdadero (true range) de cada barra
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Media de rango de las atr_n barras previas (excluyendo la actual)
    avg_range = tr.shift(1).rolling(window=atr_n, min_periods=atr_n).mean()

    # Rango de la última barra cerrada (la anterior a la actual)
    last_tr = tr.shift(1)

    ratio_rango = last_tr / avg_range

    hour = df.index.hour
    hour_series = pd.Series(hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["trend_return"] = trend_return
    out["true_range"] = tr
    out["avg_range"] = avg_range
    out["ratio_rango"] = ratio_rango
    out["hour"] = hour_series
    return out


def generate_signals(df, entry_hour, exit_hour, trend_n, mult_rango, atr_n):
    ind = indicators(df, entry_hour, exit_hour, trend_n, mult_rango, atr_n)

    hour = ind["hour"]
    trend_return = ind["trend_return"]
    ratio_rango = ind["ratio_rango"]

    trend_ok = trend_return > 0
    no_choque = ratio_rango <= mult_rango
    valid = trend_ok & no_choque & ratio_rango.notna() & trend_return.notna()

    entry_mask = (hour == entry_hour) & valid
    exit_hour_mask = (hour == exit_hour)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hold_max = 48  # tope de barras en posición (2 días de sesión de 1h) para evitar cuelgues indefinidos

    in_position = False
    bars_held = 0

    entry_arr = entry_mask.to_numpy()
    exit_hour_arr = exit_hour_mask.to_numpy()
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_hour_arr[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits