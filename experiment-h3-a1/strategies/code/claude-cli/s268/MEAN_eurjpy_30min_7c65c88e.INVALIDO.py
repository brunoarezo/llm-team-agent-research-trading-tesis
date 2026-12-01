import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),        # ventana para ATR y volumen medio de referencia
    "umbral_r": (1.0, 4.0, "float"),  # desplazamiento minimo exigido, en multiplos de ATR
    "umbral_v": (0.3, 1.0, "float"),  # techo de actividad relativa (fraccion del volumen medio)
    "hold_max": (5, 40, "int"),       # barras maximas en posicion antes de salir por tiempo
}


def indicators(df, n_atr, umbral_r, umbral_v, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    bar_return = close - prev_close
    r = bar_return.abs() / atr

    vol_ma = volume.rolling(n_atr, min_periods=n_atr).mean().replace(0, np.nan)
    v = volume / vol_ma

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_return": bar_return,
            "r": r,
            "v": v,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, umbral_r, umbral_v, hold_max):
    ind = indicators(df, n_atr, umbral_r, umbral_v, hold_max)

    close = df["close"]
    prev_close = close.shift(1)

    raw_entry = (ind["r"] > umbral_r) & (ind["v"] < umbral_v) & (ind["bar_return"] < 0)
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    prev_close_vals = prev_close.values
    raw_entry_vals = raw_entry.values

    in_position = False
    bars_held = 0
    target_price = None

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                target_price = prev_close_vals[i]
        else:
            bars_held += 1
            reached_target = (
                target_price is not None
                and not np.isnan(target_price)
                and close_vals[i] > target_price
            )
            if reached_target or bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                target_price = None

    return entries, exits