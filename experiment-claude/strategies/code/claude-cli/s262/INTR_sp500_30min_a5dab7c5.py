import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (12, 16, "int"),     # hora del día (0-23) de inicio de la barra de entrada, tramo central americano
    "drop_min": (0.3, 3.0, "float"),      # múltiplo de ATR30 exigido a la caída intradía acumulada
    "atr_n": (5, 30, "int"),              # nº de barras de 30min para el rango verdadero medio
    "hold_bars": (2, 12, "int"),          # nº de barras de 30min que se mantiene la posición
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, hora_entrada, drop_min, atr_n, hold_bars):
    idx = df.index
    day = idx.normalize() if hasattr(idx, "normalize") else pd.Series(idx.date, index=idx)

    open_day = df["open"].groupby(day).transform("first")

    # Retorno acumulado desde la apertura del día hasta el cierre de la barra
    # inmediatamente anterior (usamos el close de la barra anterior, nunca la actual).
    prev_close = df["close"].shift(1)
    same_day_as_prev = day == pd.Series(day, index=idx).shift(1)
    cum_ret_prev_close = (prev_close - open_day) / open_day
    cum_ret_prev_close = cum_ret_prev_close.where(same_day_as_prev)

    # Rango verdadero medio de 30min sobre las últimas atr_n barras cerradas
    # (excluye la barra actual mediante shift(1)).
    tr = _true_range(df)
    atr30 = tr.rolling(window=atr_n, min_periods=atr_n).mean().shift(1)

    hour_start = idx.hour if hasattr(idx, "hour") else pd.Series(idx, index=idx).dt.hour
    is_entry_hour = pd.Series(hour_start, index=idx) == hora_entrada

    drop_threshold = drop_min * (atr30 / open_day)
    magnitude_drop = (-cum_ret_prev_close)

    out = pd.DataFrame(index=idx)
    out["open_day"] = open_day
    out["cum_ret_prev_close"] = cum_ret_prev_close
    out["atr30"] = atr30
    out["drop_threshold"] = drop_threshold
    out["magnitude_drop"] = magnitude_drop
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["bars_since_day_start"] = df.groupby(day).cumcount().astype(float)
    return out


def generate_signals(df, hora_entrada, drop_min, atr_n, hold_bars):
    ind = indicators(df, hora_entrada, drop_min, atr_n, hold_bars)
    idx = df.index
    day = idx.normalize() if hasattr(idx, "normalize") else pd.Series(idx.date, index=idx)

    valid = ind["cum_ret_prev_close"].notna() & ind["atr30"].notna()
    is_negative = ind["cum_ret_prev_close"] < 0
    exceeds_drop = ind["magnitude_drop"] > ind["drop_threshold"]
    is_entry_hour = ind["is_entry_hour"] > 0.5
    # Evita entrar en la primera barra del día (no habría retorno acumulado válido).
    not_first_bar = ind["bars_since_day_start"] > 0

    entries = (is_entry_hour & is_negative & exceeds_drop & valid & not_first_bar).fillna(False)

    n = len(df)
    entry_positions = np.flatnonzero(entries.to_numpy())

    exits = pd.Series(False, index=idx)

    day_arr = pd.Series(day, index=idx).to_numpy()
    open_day_arr = ind["open_day"].to_numpy()
    close_arr = df["close"].to_numpy()

    for pos in entry_positions:
        current_day = day_arr[pos]
        target_pos = min(pos + hold_bars, n - 1)
        exit_pos = target_pos
        # Recorre las barras posteriores a la entrada dentro de la misma sesión;
        # sale antes si el precio supera la apertura del día.
        for j in range(pos + 1, target_pos + 1):
            if day_arr[j] != current_day:
                exit_pos = j - 1 if j - 1 > pos else pos
                break
            if close_arr[j] > open_day_arr[j]:
                exit_pos = j
                break
        else:
            exit_pos = target_pos

        if exit_pos <= pos:
            exit_pos = min(pos + 1, n - 1)

        exits.iloc[exit_pos] = True

    return entries, exits