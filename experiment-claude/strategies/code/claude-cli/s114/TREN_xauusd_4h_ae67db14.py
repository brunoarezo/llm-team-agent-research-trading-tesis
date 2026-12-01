import numpy as np
import pandas as pd

PARAM_SPACE = {
    "fast_ma": (5, 40, "int"),
    "slow_ma": (40, 150, "int"),
    "atr_n": (5, 30, "int"),
    "atr_ref": (20, 120, "int"),
    "atr_mult": (1.5, 6.0, "float"),
}

# Barras mínimas de espera tras una salida antes de permitir una reentrada.
# Es una constante de diseño (no un parámetro libre a optimizar): fija el
# tiempo de "enfriamiento" tras un stop de rango.
_REENTRY_GAP = 3


def _true_range(df):
    prev_close = df["close"].shift(1)
    range1 = df["high"] - df["low"]
    range2 = (df["high"] - prev_close).abs()
    range3 = (df["low"] - prev_close).abs()
    return pd.concat([range1, range2, range3], axis=1).max(axis=1)


def indicators(df, fast_ma, slow_ma, atr_n, atr_ref, atr_mult):
    close = df["close"]

    ema_fast = close.ewm(span=fast_ma, adjust=False).mean()
    ema_slow = close.ewm(span=slow_ma, adjust=False).mean()

    true_range = _true_range(df)
    atr = true_range.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_avg = atr.rolling(window=atr_ref, min_periods=atr_ref).mean()

    trend_up = (ema_fast > ema_slow).astype(float)
    vol_expansion = (atr > atr_avg).astype(float)

    out = pd.DataFrame(
        {
            "ema_fast": ema_fast,
            "ema_slow": ema_slow,
            "true_range": true_range,
            "atr": atr,
            "atr_avg": atr_avg,
            "trend_up": trend_up,
            "vol_expansion": vol_expansion,
        },
        index=df.index,
    )
    # atr_mult no genera una columna propia: se usa directamente en el
    # cálculo del trailing stop dentro de generate_signals.
    out["atr_mult"] = atr_mult
    return out


def generate_signals(df, fast_ma, slow_ma, atr_n, atr_ref, atr_mult):
    ind = indicators(df, fast_ma, slow_ma, atr_n, atr_ref, atr_mult)
    close = df["close"]

    ema_fast = ind["ema_fast"].to_numpy()
    ema_slow = ind["ema_slow"].to_numpy()
    atr = ind["atr"].to_numpy()
    atr_avg = ind["atr_avg"].to_numpy()
    close_np = close.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    highest_close = -np.inf
    # Se inicializa alto para no bloquear la primera entrada posible.
    bars_since_exit = _REENTRY_GAP

    for i in range(n):
        if (
            np.isnan(ema_fast[i])
            or np.isnan(ema_slow[i])
            or np.isnan(atr[i])
            or np.isnan(atr_avg[i])
        ):
            continue

        trend_ok = ema_fast[i] > ema_slow[i]
        vol_ok = atr[i] > atr_avg[i]
        cond = trend_ok and vol_ok

        if in_position:
            if close_np[i] > highest_close:
                highest_close = close_np[i]
            stop_price = highest_close - atr_mult * atr[i]
            if (not trend_ok) or (close_np[i] < stop_price):
                exits[i] = True
                in_position = False
                bars_since_exit = 0
                highest_close = -np.inf
        else:
            if bars_since_exit < _REENTRY_GAP:
                bars_since_exit += 1
            if cond and bars_since_exit >= _REENTRY_GAP:
                entries[i] = True
                in_position = True
                highest_close = close_np[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits