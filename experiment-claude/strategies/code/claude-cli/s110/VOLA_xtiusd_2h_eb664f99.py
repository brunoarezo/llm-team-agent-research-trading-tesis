import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "exp_mult": (1.2, 3.0, "float"),
    "vol_mult": (1.2, 3.0, "float"),
    "recup_pct": (0.4, 0.9, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, atr_n, exp_mult, vol_mult, recup_pct, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    prev_low = low.shift(1)

    # Rango verdadero de la barra actual (usa solo close_{i-1}, dato ya conocido)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR y volumen medio calculados con datos hasta i-1 (shift evita usar la barra actual)
    atr_prev = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)
    avg_volume_prev = volume.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    bar_range = (high - low).replace(0, np.nan)
    recup_ratio = (close - low) / bar_range

    tr_ratio = tr / atr_prev.replace(0, np.nan)
    vol_ratio = volume / avg_volume_prev.replace(0, np.nan)

    fell = ((close < open_) | (low < prev_low)).astype(float)

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr_prev": atr_prev,
            "avg_volume_prev": avg_volume_prev,
            "tr_ratio": tr_ratio,
            "vol_ratio": vol_ratio,
            "recup_ratio": recup_ratio,
            "fell": fell,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, exp_mult, vol_mult, recup_pct, hold_bars):
    ind = indicators(df, atr_n, exp_mult, vol_mult, recup_pct, hold_bars)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]
    prev_low = low.shift(1)

    tr = ind["tr"]
    atr_prev = ind["atr_prev"]
    avg_volume_prev = ind["avg_volume_prev"]
    recup_ratio = ind["recup_ratio"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    stop_mult = 0.5  # constante fija de protección, no es parámetro libre

    in_position = False
    entry_idx = -1
    entry_high = None
    stop_level = None

    for i in range(n):
        if not in_position:
            a_prev = atr_prev.iloc[i]
            v_prev = avg_volume_prev.iloc[i]
            if pd.isna(a_prev) or pd.isna(v_prev) or a_prev == 0 or v_prev == 0:
                continue

            liquidation = (tr.iloc[i] >= exp_mult * a_prev) and (
                volume.iloc[i] >= vol_mult * v_prev
            )
            if not liquidation:
                continue

            pl = prev_low.iloc[i]
            direction = (close.iloc[i] < open_.iloc[i]) or (
                not pd.isna(pl) and low.iloc[i] < pl
            )
            if not direction:
                continue

            rr = recup_ratio.iloc[i]
            if pd.isna(rr) or rr < recup_pct:
                continue

            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_high = high.iloc[i]
            stop_level = low.iloc[i] - stop_mult * a_prev
        else:
            if close.iloc[i] > entry_high:
                exits.iloc[i] = True
                in_position = False
            elif close.iloc[i] < stop_level:
                exits.iloc[i] = True
                in_position = False
            elif (i - entry_idx) >= hold_bars:
                exits.iloc[i] = True
                in_position = False

    return entries, exits