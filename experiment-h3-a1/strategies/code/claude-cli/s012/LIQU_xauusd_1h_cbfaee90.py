import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (60, 200, "int"),
    "gap_threshold": (0.5, 2.5, "float"),
    "hold_bars": (4, 16, "int"),
}


def _weekly_reopen_mask(df):
    # Detecta la primera barra tras el hueco de reapertura semanal:
    # el intervalo entre esta barra y la anterior es mayor que el paso
    # normal de una barra horaria (indica el cierre de fin de semana).
    idx = df.index.to_series()
    delta = idx.diff()
    normal_step = delta.median()
    is_reopen = delta > (normal_step * 1.5)
    is_reopen.iloc[0] = False
    return is_reopen.fillna(False)


def indicators(df, vol_lookback, gap_threshold, hold_bars):
    close = df["close"]
    open_ = df["open"]

    reopen_mask = _weekly_reopen_mask(df)

    # Cierre previo a la barra actual (última barra del viernes en el caso
    # de reapertura). Usa shift(1), solo información pasada.
    prev_close = close.shift(1)

    # Hueco crudo respecto al cierre anterior.
    raw_gap = (open_ / prev_close) - 1.0

    # Volatilidad horaria reciente, calculada solo con datos hasta la barra
    # anterior (shift(1) evita usar la barra actual en su propia normalización).
    hourly_ret = close.pct_change()
    vol = hourly_ret.rolling(vol_lookback, min_periods=vol_lookback).std().shift(1)

    gap_normalized = raw_gap / vol

    # Solo tiene sentido el valor en las barras de reapertura; en el resto
    # se deja como NaN para dejar claro que no aplica.
    gap_normalized = gap_normalized.where(reopen_mask)

    out = pd.DataFrame(index=df.index)
    out["reopen_mask"] = reopen_mask
    out["raw_gap"] = raw_gap
    out["vol"] = vol
    out["gap_normalized"] = gap_normalized
    out["prev_close_friday"] = prev_close.where(reopen_mask).ffill()
    return out


def generate_signals(df, vol_lookback, gap_threshold, hold_bars):
    ind = indicators(df, vol_lookback, gap_threshold, hold_bars)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    reopen_mask = ind["reopen_mask"].to_numpy()
    gap_norm = ind["gap_normalized"].to_numpy()
    friday_close = ind["prev_close_friday"].to_numpy()
    close_vals = close.to_numpy()

    in_position = False
    entry_i = -1
    friday_close_at_entry = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry = i - entry_i
            recovered = close_vals[i] >= friday_close_at_entry
            timed_out = bars_since_entry >= hold_bars
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                continue

        if not in_position and reopen_mask[i]:
            g = gap_norm[i]
            if not np.isnan(g) and g < -gap_threshold:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
                friday_close_at_entry = friday_close[i]

    return entries, exits