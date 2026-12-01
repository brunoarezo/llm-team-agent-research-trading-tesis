import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_bars": (2, 12, "int"),
    "drop_sigma": (1.0, 4.0, "float"),
    "hold_bars": (4, 48, "int"),
    "rebote_frac": (0.2, 0.8, "float"),
    "pos_in_range_min": (0.1, 0.6, "float"),
}


def indicators(df, drop_bars, drop_sigma, hold_bars, rebote_frac, pos_in_range_min):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno acumulado de las ultimas drop_bars barras (solo pasado/presente)
    ret_drop = close / close.shift(drop_bars) - 1.0

    # Desviacion tipica de ese retorno sobre las ultimas 200 barras (rolling, sin centrar)
    vol_200 = ret_drop.rolling(200, min_periods=drop_bars + 1).std()

    # Umbral dinamico de caida (negativo)
    drop_threshold = -drop_sigma * vol_200

    # Posicion del cierre dentro del rango de la barra actual (0 = low, 1 = high)
    rng = (high - low).replace(0, np.nan)
    pos_in_range = (close - low) / rng

    weekday = pd.Series(df.index.weekday, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_drop"] = ret_drop
    out["vol_200"] = vol_200
    out["drop_threshold"] = drop_threshold
    out["pos_in_range"] = pos_in_range
    out["weekday"] = weekday
    out["hour"] = hour
    return out


def generate_signals(df, drop_bars, drop_sigma, hold_bars, rebote_frac, pos_in_range_min):
    ind = indicators(df, drop_bars, drop_sigma, hold_bars, rebote_frac, pos_in_range_min)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close = df["close"].to_numpy()
    weekday = ind["weekday"].to_numpy()
    hour = ind["hour"].to_numpy()
    ret_drop = ind["ret_drop"].to_numpy()
    threshold = ind["drop_threshold"].to_numpy()
    pos_in_range = ind["pos_in_range"].to_numpy()

    # Hora institucional de reapertura del lunes (fija, no es un parametro libre)
    REOPEN_HOUR = 9

    in_position = False
    entry_i = -1
    entry_price = np.nan
    drop_amount = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_i
            recovered = (not np.isnan(drop_amount)) and (
                close[i] >= entry_price + rebote_frac * drop_amount
            )
            held_out = bars_held >= hold_bars
            monday_reopen = (weekday[i] == 0) and (hour[i] >= REOPEN_HOUR)

            if recovered or held_out or monday_reopen:
                exits[i] = True
                in_position = False
            continue

        if i < drop_bars:
            continue

        is_weekend = (weekday[i] == 5) or (weekday[i] == 6)
        if not is_weekend:
            continue

        if np.isnan(threshold[i]) or np.isnan(ret_drop[i]) or np.isnan(pos_in_range[i]):
            continue

        condicion_caida = ret_drop[i] < threshold[i]
        condicion_rebote_parcial = pos_in_range[i] > pos_in_range_min

        if condicion_caida and condicion_rebote_parcial:
            entries[i] = True
            in_position = True
            entry_i = i
            entry_price = close[i]
            amount = close[i - drop_bars] - close[i]
            drop_amount = amount if amount > 0 else np.nan

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)