import numpy as np
import pandas as pd

PARAM_SPACE = {
    "buf": (0.1, 1.5, "float"),
    "na": (20, 150, "int"),
    "hold": (12, 144, "int"),
}

_ILIQUID_HOURS = (0, 2, 4, 6, 8)
_CANDIDATE_HOURS = (10, 12, 14, 16)


def _broker_level(df):
    """Nivel(d): maximo de los high de las barras 00:00-08:00 del mismo dia,
    propagado (ffill) hacia las barras posteriores del mismo dia (candidatas).
    No usa informacion futura: solo se lee en barras >= 10:00, cuando las
    cinco barras iliquidas ya cerraron."""
    day = df.index.normalize()
    hour = df.index.hour
    mask_iliquid = pd.Series(hour, index=df.index).isin(_ILIQUID_HOURS)
    masked_high = df["high"].where(mask_iliquid)
    day_cummax = masked_high.groupby(day).cummax()
    level = day_cummax.groupby(day).ffill()
    return level


def _atr(df, na):
    """ATR sobre las na barras de 2h ANTERIORES a la barra actual (dato cerrado)."""
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(na, min_periods=na).mean().shift(1)
    return atr


def indicators(df, buf, na, hold):
    level = _broker_level(df)
    atr = _atr(df, na)
    threshold = level + buf * atr
    dist = df["close"] - threshold

    out = pd.DataFrame(index=df.index)
    out["level"] = level
    out["atr"] = atr
    out["threshold"] = threshold
    out["dist_to_threshold"] = dist
    out["hour"] = df.index.hour
    return out


def generate_signals(df, buf, na, hold):
    ind = indicators(df, buf, na, hold)

    n = len(df)
    hour = ind["hour"].to_numpy()
    level = ind["level"].to_numpy()
    atr = ind["atr"].to_numpy()
    close = df["close"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    candidate_hours = set(_CANDIDATE_HOURS)

    in_pos = False
    pending_exit = False
    entry_level = np.nan
    entry_bar = -1

    for i in range(n):
        if in_pos and pending_exit:
            # Salida forzada diferida porque la barra de disparo era 00:00.
            exits[i] = True
            in_pos = False
            pending_exit = False
            entry_level = np.nan
            entry_bar = -1
            continue

        if not in_pos:
            if hour[i] in candidate_hours:
                lv = level[i]
                at = atr[i]
                if not np.isnan(lv) and not np.isnan(at):
                    if close[i] > lv + buf * at:
                        entries[i] = True
                        in_pos = True
                        entry_level = lv
                        entry_bar = i
        else:
            invalidated = close[i] < entry_level
            time_exit = (i - entry_bar) >= hold
            if invalidated or time_exit:
                if hour[i] == 0:
                    pending_exit = True
                else:
                    exits[i] = True
                    in_pos = False
                    entry_level = np.nan
                    entry_bar = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits