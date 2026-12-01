import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_atr": (0.5, 3.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "vol_lb": (10, 100, "int"),
    "hold_max": (3, 30, "int"),
    "atr_len": (7, 21, "int"),
}


def indicators(df, drop_atr, vol_mult, vol_lb, hold_max, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # True range y ATR calculados solo con datos hasta la barra actual,
    # pero se usa la versión desplazada (ATR "previo") para que la propia
    # barra de caída no infle su propio umbral de disparo.
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()
    atr_prev = atr.shift(1)

    # Retorno de la barra en unidades de precio (mismas unidades que el ATR).
    bar_return = close - open_

    # Media de volumen de tics desplazada: no incluye la propia barra de
    # liquidación, así que un pico de volumen no arrastra su propio promedio.
    vol_ma_prev = volume.rolling(vol_lb).mean().shift(1)

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["atr_prev"] = atr_prev
    out["drop_threshold"] = -drop_atr * atr_prev
    out["volume"] = volume
    out["vol_ma_prev"] = vol_ma_prev
    out["vol_threshold"] = vol_mult * vol_ma_prev
    out["close_pos"] = close_pos
    return out


def generate_signals(df, drop_atr, vol_mult, vol_lb, hold_max, atr_len):
    ind = indicators(df, drop_atr, vol_mult, vol_lb, hold_max, atr_len)

    cond_drop = ind["bar_return"] < ind["drop_threshold"]
    cond_vol = ind["volume"] > ind["vol_threshold"]
    cond_close = ind["close_pos"] > 0.66

    raw_entry = (cond_drop & cond_vol & cond_close).fillna(False).to_numpy()

    high = df["high"].to_numpy()
    close = df["close"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_high = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if close[i] > entry_high or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                entry_high = np.nan
                bars_held = 0

        if not in_position and raw_entry[i]:
            entries[i] = True
            in_position = True
            entry_high = high[i]
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits