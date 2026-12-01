import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "desplaz_z": (0.2, 2.5, "float"),
    "recup_pct": (0.3, 0.9, "float"),
    "hold_bars": (1, 12, "int"),
}


def _first_bar_of_day_mask(df):
    dates = pd.Series(df.index.date, index=df.index)
    prev_dates = dates.shift(1)
    is_first = dates != prev_dates
    is_first.iloc[0] = False  # no previous day's close to compare against
    return is_first


def indicators(df, atr_n, desplaz_z, recup_pct, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = (high - low)
    # ATR calculado hasta la barra anterior (desplazado), nunca usa la barra actual
    atr = rango.rolling(window=atr_n, min_periods=atr_n).mean().shift(1)

    is_first_bar = _first_bar_of_day_mask(df)

    # Close de la última barra del día de calendario anterior: el cierre de la
    # barra inmediatamente previa a la primera barra del día actual.
    prev_day_close = close.shift(1)

    # Desplazamiento normalizado por ATR, solo tiene sentido en la barra de apertura
    desplazamiento_norm = (close - prev_day_close) / atr

    # Posición de cierre dentro del rango de la propia barra (absorción)
    recuperacion = (close - low) / (high - low)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["is_first_bar"] = is_first_bar.astype(float)
    out["prev_day_close"] = prev_day_close
    out["desplazamiento_norm"] = desplazamiento_norm
    out["recuperacion"] = recuperacion
    return out


def generate_signals(df, atr_n, desplaz_z, recup_pct, hold_bars):
    ind = indicators(df, atr_n, desplaz_z, recup_pct, hold_bars)

    is_first_bar = ind["is_first_bar"].astype(bool)
    prev_day_close = ind["prev_day_close"]
    desplazamiento_norm = ind["desplazamiento_norm"]
    recuperacion = ind["recuperacion"]
    close = df["close"]

    cond_hueco_bajista = close < prev_day_close
    cond_desplazamiento = desplazamiento_norm < -desplaz_z
    cond_absorcion = recuperacion > recup_pct

    entries_raw = is_first_bar & cond_hueco_bajista & cond_desplazamiento & cond_absorcion
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_prev_day_close = np.nan

    entry_positions = np.flatnonzero(entries_raw.to_numpy())
    entry_set = set(entry_positions.tolist())

    for i in range(n):
        if not in_position:
            if i in entry_set:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_prev_day_close = prev_day_close.iloc[i]
        else:
            bars_held = i - entry_idx
            hueco_cerrado = close.iloc[i] >= entry_prev_day_close if pd.notna(entry_prev_day_close) else False
            if bars_held >= hold_bars or hueco_cerrado:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_prev_day_close = np.nan

    if in_position and n > 0:
        exits.iloc[-1] = True

    return entries, exits