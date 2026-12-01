import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dias_ref": (1, 3, "int"),
    "buffer_atr": (0.1, 0.6, "float"),
    "atr_len": (14, 36, "int"),
    "trail_atr": (1.5, 3.5, "float"),
    "max_hold": (12, 84, "int"),
}


def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_len, adjust=False, min_periods=atr_len).mean()
    return atr


def _prev_day_high(df, dias_ref):
    # Máximo del día natural, calculado solo con barras ya cerradas.
    day = df.index.normalize()
    daily_high = df.groupby(day)["high"].max()
    # Para cada barra, el máximo diario del día al que pertenece.
    cur_day_high = daily_high.reindex(day).to_numpy()
    cur_day_high = pd.Series(cur_day_high, index=df.index)
    # Desplazamos por días naturales: el máximo de "dias_ref" días antes
    # del día de la barra actual, usando únicamente días completos previos.
    unique_days = daily_high.index
    shifted = daily_high.shift(dias_ref)
    ref_high_by_day = shifted.reindex(day)
    ref_high = pd.Series(ref_high_by_day.to_numpy(), index=df.index)
    return ref_high, day


def indicators(df, dias_ref, buffer_atr, atr_len, trail_atr, max_hold):
    atr = _atr(df, atr_len)
    ref_high, day = _prev_day_high(df, dias_ref)
    nivel_entrada = ref_high + buffer_atr * atr

    close = df["close"]
    distancia_umbral = close - nivel_entrada

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ref_high"] = ref_high
    out["nivel_entrada"] = nivel_entrada
    out["distancia_umbral"] = distancia_umbral
    out["day"] = day
    return out


def generate_signals(df, dias_ref, buffer_atr, atr_len, trail_atr, max_hold):
    ind = indicators(df, dias_ref, buffer_atr, atr_len, trail_atr, max_hold)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    nivel_entrada = ind["nivel_entrada"].to_numpy()
    day_codes = ind["day"].to_numpy()
    close_vals = close.to_numpy()
    atr_vals = ind["atr"].to_numpy()

    in_position = False
    entry_idx = -1
    highest_close = -np.inf
    last_entry_day = None

    for i in range(n):
        if not in_position:
            lvl = nivel_entrada[i]
            if (
                not np.isnan(lvl)
                and not np.isnan(atr_vals[i])
                and close_vals[i] > lvl
                and day_codes[i] != last_entry_day
            ):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                highest_close = close_vals[i]
                last_entry_day = day_codes[i]
        else:
            highest_close = max(highest_close, close_vals[i])
            trail_stop = highest_close - trail_atr * atr_vals[i] if not np.isnan(atr_vals[i]) else -np.inf
            bars_held = i - entry_idx
            hit_trail = close_vals[i] <= trail_stop
            hit_time = bars_held >= max_hold
            if hit_trail or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                highest_close = -np.inf

    return entries, exits