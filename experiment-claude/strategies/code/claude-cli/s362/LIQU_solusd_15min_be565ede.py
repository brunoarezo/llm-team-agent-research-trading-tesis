import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "drop_atr": (0.5, 3.0, "float"),
    "vol_mult": (1.0, 4.0, "float"),
    "target_atr": (0.3, 2.5, "float"),
    "hold_max": (4, 48, "int"),
}


def indicators(df, atr_len, drop_atr, vol_mult, target_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # True range y ATR en precio, usando solo información pasada/actual.
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    # ATR expresado como retorno (sobre el cierre anterior) para compararlo
    # directamente con el retorno de la barra.
    atr_ret = atr / prev_close

    # Retorno de la barra ya cerrada.
    ret = close.pct_change()

    # Volumen de tics relativo a su media reciente. vol_lookback se deriva de
    # atr_len (no es un parámetro libre adicional) para mantener <=5 params.
    vol_lookback = int(max(5, atr_len * 2))
    vol_ma = volume.rolling(vol_lookback, min_periods=vol_lookback).mean()

    # Posición del cierre dentro del rango de la barra.
    bar_range = (high - low).replace(0, np.nan)
    range_pos = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_ret"] = atr_ret
    out["ret"] = ret
    out["vol_ma"] = vol_ma
    out["range_pos"] = range_pos
    out["drop_threshold"] = -drop_atr * atr_ret
    out["vol_threshold"] = vol_mult * vol_ma
    return out


def generate_signals(df, atr_len, drop_atr, vol_mult, target_atr, hold_max):
    ind = indicators(df, atr_len, drop_atr, vol_mult, target_atr, hold_max)

    cond_drop = ind["ret"] < ind["drop_threshold"]
    cond_vol = df["volume"] > ind["vol_threshold"]
    cond_pos = ind["range_pos"] < (1.0 / 3.0)

    raw_entry = (cond_drop & cond_vol & cond_pos).fillna(False)

    close_vals = df["close"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    raw_vals = raw_entry.to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    target_price = 0.0
    bars_in_pos = 0

    for i in range(n):
        if not in_pos:
            if raw_vals[i] and not np.isnan(atr_vals[i]) and atr_vals[i] > 0:
                in_pos = True
                entries[i] = True
                entry_price = close_vals[i]
                target_price = entry_price + target_atr * atr_vals[i]
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if close_vals[i] >= target_price or bars_in_pos >= hold_max:
                exits[i] = True
                in_pos = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits