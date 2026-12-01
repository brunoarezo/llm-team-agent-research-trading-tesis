import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (8, 32, "int"),
    "c": (0.1, 0.3, "float"),
    "hold": (6, 18, "int"),
}


def indicators(df, k, c, hold):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    floor = low.shift(1).rolling(window=k, min_periods=k).min()
    ceiling = high.shift(1).rolling(window=k, min_periods=k).max()
    atr = tr.shift(1).rolling(window=k, min_periods=k).mean()

    threshold = floor + c * atr
    margin = close - threshold

    out = pd.DataFrame(index=df.index)
    out["floor"] = floor
    out["ceiling"] = ceiling
    out["atr"] = atr
    out["threshold"] = threshold
    out["margin"] = margin
    out["sweep"] = (low < floor).astype(float)
    return out


def generate_signals(df, k, c, hold):
    low = df["low"]
    high = df["high"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    floor = low.shift(1).rolling(window=k, min_periods=k).min()
    ceiling = high.shift(1).rolling(window=k, min_periods=k).max()
    atr = tr.shift(1).rolling(window=k, min_periods=k).mean()

    threshold = floor + c * atr

    hour = df.index.hour
    hour_ok = pd.Series(hour != 0, index=df.index)

    raw_entry = (low < floor) & (close > threshold) & hour_ok
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_ceiling = np.nan

    hour_arr = hour
    close_arr = close.values
    ceiling_arr = ceiling.values
    raw_entry_arr = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_ceiling = ceiling_arr[i]
        else:
            bars_held = i - entry_idx
            target_hit = (not np.isnan(entry_ceiling)) and (close_arr[i] > entry_ceiling)
            time_exit = bars_held >= hold

            if target_hit or time_exit:
                if hour_arr[i] == 0:
                    # desplazar la salida a la barra siguiente (hora 04)
                    continue
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_ceiling = np.nan

    # si quedó pendiente una salida desplazada y no hubo más barras, forzar cierre
    # en la última barra disponible para no dejar posiciones abiertas sin señal
    if in_position:
        exits.iloc[-1] = True

    return entries, exits