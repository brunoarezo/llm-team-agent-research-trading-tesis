import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "vol_n": (10, 60, "int"),
    "ret_k": (0.3, 2.5, "float"),
    "vol_ratio": (0.2, 1.0, "float"),
    "stop_k": (0.5, 3.0, "float"),
}

# Tramo estructural fijo de baja liquidez (cierre NY -> apertura Londres, hora UTC).
# No es un parametro optimizable: es una restriccion horaria estructural.
_LOW_LIQUIDITY_HOURS = frozenset([21, 22, 23, 0, 1, 2, 3, 4, 5, 6])

# Limite de barras en posicion (~6h en 15min). Es un tope de seguridad fijo,
# no un parametro libre de la estrategia.
_HOLD_MAX_BARS = 24


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_n, vol_n, ret_k, vol_ratio, stop_k):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    r = ret / atr.replace(0.0, np.nan)

    vol_median = volume.rolling(vol_n, min_periods=vol_n).median()
    act = volume / vol_median.replace(0.0, np.nan)

    hour = df.index.hour
    is_low_liq_hour = pd.Series(
        np.isin(hour, list(_LOW_LIQUIDITY_HOURS)).astype(float),
        index=df.index,
    )

    dislocation_prev = (
        (r.shift(1) < -ret_k)
        & (act.shift(1) < vol_ratio)
        & (is_low_liq_hour.shift(1) == 1.0)
    ).astype(float)

    confirmation = (close >= close.shift(1)).astype(float)

    out = pd.DataFrame(
        {
            "ret": ret,
            "atr": atr,
            "r": r,
            "vol_median": vol_median,
            "act": act,
            "is_low_liq_hour": is_low_liq_hour,
            "dislocation_prev": dislocation_prev,
            "confirmation": confirmation,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, vol_n, ret_k, vol_ratio, stop_k):
    ind = indicators(df, atr_n, vol_n, ret_k, vol_ratio, stop_k)

    close = df["close"].values
    low = df["low"].values
    atr = ind["atr"].values

    dislocation_prev = ind["dislocation_prev"].values == 1.0
    confirmation = ind["confirmation"].values == 1.0
    entries_raw = dislocation_prev & confirmation

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    recovery_level = np.nan
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            c = close[i]
            if not np.isnan(c):
                cond_recover = c >= recovery_level
                cond_stop = c < stop_level
                cond_hold = bars_held >= _HOLD_MAX_BARS
                if cond_recover or cond_stop or cond_hold:
                    exits[i] = True
                    in_position = False

        if (
            (not in_position)
            and entries_raw[i]
            and i >= 2
            and not np.isnan(atr[i - 1])
        ):
            entries[i] = True
            in_position = True
            bars_held = 0
            recovery_level = close[i - 2]
            stop_level = low[i - 1] - stop_k * atr[i - 1]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s