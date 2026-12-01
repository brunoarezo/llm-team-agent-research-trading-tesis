import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (8, 30, "int"),
    "b": (0.1, 0.6, "float"),
    "c": (1, 4, "int"),
    "hold": (4, 22, "int"),
}


def _atr(df, period=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return atr


def indicators(df, n, b, c, hold):
    high = df["high"]
    close = df["close"]

    atr0 = _atr(df, 14)

    # nivel techo: maximo de los n highs anteriores a la barra actual (no incluye actual)
    level = high.shift(1).rolling(window=n, min_periods=n).max()

    # colchon minimo de ruptura
    threshold = level + b * atr0

    broke_with_cushion = close >= threshold

    out = pd.DataFrame(index=df.index)
    out["atr0"] = atr0
    out["level"] = level
    out["threshold"] = threshold
    out["broke_with_cushion"] = broke_with_cushion.astype(float)
    out["invalidation_level"] = level - 0.5 * atr0

    return out


def generate_signals(df, n, b, c, hold):
    n = int(n)
    c = int(c)
    hold = int(hold)

    ind = indicators(df, n, b, c, hold)
    close = df["close"]

    level = ind["level"]
    threshold = ind["threshold"]
    invalidation_level = ind["invalidation_level"]
    broke_with_cushion = ind["broke_with_cushion"].astype(bool)

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Hora de broker: se usa la hora del index si existe, para excluir 00:00
    try:
        hours = df.index.hour
    except AttributeError:
        hours = np.full(n_bars, -1)

    hold_min = max(1, hold - 4)  # rejilla de hold: salida no antes de hold_min, no despues de hard_cap
    hard_cap = min(hold, 26)
    if hold_min > hard_cap:
        hold_min = hard_cap

    is_midnight = (hours == 0)

    valid_level = level.notna() & threshold.notna() & invalidation_level.notna()

    # condicion de c cierres consecutivos por encima de threshold (nivel + colchon congelado en la barra que confirma la ruptura)
    # usamos una ventana rodante de tamaño c sobre broke_with_cushion para marcar confirmacion
    bwc_int = broke_with_cushion.astype(int)
    consecutive_ok = bwc_int.rolling(window=c, min_periods=c).sum() == c

    entry_signal = (consecutive_ok & valid_level & (~is_midnight)).fillna(False)

    in_position = False
    entry_idx = None
    level_at_entry = None
    invalidation_at_entry = None

    entries_list = [False] * n_bars
    exits_list = [False] * n_bars

    pos_level = None
    pos_invalidation = None
    pending_exit = False  # salida pospuesta por barra de medianoche

    for i in range(n_bars):
        if not in_position:
            if entry_signal.iloc[i]:
                entries_list[i] = True
                in_position = True
                entry_idx = i
                pos_level = level.iloc[i]
                pos_invalidation = invalidation_level.iloc[i]
                pending_exit = False
        else:
            bars_held = i - entry_idx
            close_i = close.iloc[i]

            invalidated = (not np.isnan(pos_invalidation)) and (close_i < pos_invalidation)
            hold_due = bars_held >= hard_cap or (bars_held >= hold_min and bars_held >= hold)

            should_exit = invalidated or hold_due or pending_exit

            if should_exit:
                if is_midnight[i]:
                    # posponer a la siguiente barra operable
                    pending_exit = True
                else:
                    exits_list[i] = True
                    in_position = False
                    entry_idx = None
                    pos_level = None
                    pos_invalidation = None
                    pending_exit = False

    entries = pd.Series(entries_list, index=df.index)
    exits = pd.Series(exits_list, index=df.index)

    return entries, exits