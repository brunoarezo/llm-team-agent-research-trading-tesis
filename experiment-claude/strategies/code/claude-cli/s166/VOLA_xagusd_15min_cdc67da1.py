import pandas as pd
import numpy as np

PARAM_SPACE = {
    "nr_n": (4, 20, "int"),
    "window": (2, 12, "int"),
    "atr_n": (7, 21, "int"),
    "atr_mult": (1.0, 5.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, nr_n, window, atr_n, atr_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = high - low

    # Barra de compresion: su rango es el minimo de las ultimas nr_n barras (incluyendola)
    rolling_min_range = rng.rolling(window=nr_n, min_periods=nr_n).min()
    is_nr = rng <= rolling_min_range + 1e-12

    # Niveles de referencia de la barra de compresion (se conocen al cierre de esa barra)
    nr_high = high.where(is_nr)
    nr_low = low.where(is_nr)

    # Se propagan hacia adelante para poder compararlos en las barras siguientes
    ref_high = nr_high.ffill()
    ref_low = nr_low.ffill()

    # Barras transcurridas desde la ultima compresion (0 en la propia barra de compresion)
    idx = pd.Series(np.arange(len(df)), index=df.index, dtype=float)
    last_nr_idx = idx.where(is_nr).ffill()
    bars_since_nr = idx - last_nr_idx

    prev_close = close.shift(1)

    # True Range y ATR (Wilder) calculados solo con datos pasados/actuales
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / atr_n, min_periods=atr_n, adjust=False).mean()

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["is_nr"] = is_nr.astype(float)
    out["ref_high"] = ref_high
    out["ref_low"] = ref_low
    out["bars_since_nr"] = bars_since_nr
    out["atr"] = atr
    return out


def generate_signals(df, nr_n, window, atr_n, atr_mult, hold_max):
    close = df["close"]
    ind = indicators(df, nr_n, window, atr_n, atr_mult, hold_max)

    ref_high = ind["ref_high"]
    ref_low = ind["ref_low"]
    bars_since_nr = ind["bars_since_nr"]
    atr = ind["atr"]
    is_nr = ind["is_nr"] > 0.5

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Valido: hay una compresion previa (no en la barra actual), dentro de la ventana,
    # y el cierre actual supera el maximo de esa barra de compresion.
    valid_ref = ref_high.notna() & (bars_since_nr > 0) & (bars_since_nr <= window)
    breakout = valid_ref & (close > ref_high) & (~is_nr)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_level = np.nan

    close_vals = close.to_numpy()
    breakout_vals = breakout.to_numpy()
    ref_low_vals = ref_low.to_numpy()
    atr_vals = atr.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if breakout_vals[i]:
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                stop_level = ref_low_vals[i]
                entries_arr[i] = True
        else:
            bars_held = i - entry_idx
            hit_stop = close_vals[i] < stop_level
            atr_at_entry = atr_vals[entry_idx]
            hit_target = (
                not np.isnan(atr_at_entry)
                and close_vals[i] >= entry_price + atr_mult * atr_at_entry
            )
            hit_time = bars_held >= hold_max

            if hit_stop or hit_target or hit_time:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_level = np.nan

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits