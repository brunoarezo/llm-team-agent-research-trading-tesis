import numpy as np
import pandas as pd

PARAM_SPACE = {
    "rango_mult": (1.1, 3.0, "float"),
    "atr_period": (5, 30, "int"),
    "target_atr": (0.5, 4.0, "float"),
    "stop_atr": (0.5, 4.0, "float"),
    "hold_max": (3, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, rango_mult, atr_period, target_atr, stop_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low
    # media de rango de las 20 barras PREVIAS (excluye la barra actual)
    avg_range_prev = rng.rolling(20).mean().shift(1)

    # posicion del cierre dentro de su propio rango (0 = low, 1 = high)
    safe_rng = rng.replace(0.0, np.nan)
    close_frac = (close - low) / safe_rng

    vol_prev = volume.shift(1)
    vol_ratio = volume / vol_prev.replace(0.0, np.nan)

    range_ratio = rng / avg_range_prev.replace(0.0, np.nan)

    tr = _true_range(df)
    atr = tr.rolling(int(atr_period)).mean()
    # ATR conocido en la apertura de la barra = ATR de la ultima barra cerrada
    atr_at_open = atr.shift(1)

    upper_band = close + target_atr * atr_at_open
    lower_band = close - stop_atr * atr_at_open

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["avg_range_prev"] = avg_range_prev
    out["range_ratio"] = range_ratio
    out["close_frac"] = close_frac
    out["volume_ratio"] = vol_ratio
    out["atr"] = atr
    out["atr_at_open"] = atr_at_open
    out["upper_band"] = upper_band
    out["lower_band"] = lower_band
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df, rango_mult, atr_period, target_atr, stop_atr, hold_max):
    n = len(df)
    idx = df.index

    open_ = df["open"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    volume = df["volume"].to_numpy(dtype=float)

    ind = indicators(df, rango_mult, atr_period, target_atr, stop_atr, hold_max)
    range_ratio = ind["range_ratio"].to_numpy(dtype=float)
    close_frac = ind["close_frac"].to_numpy(dtype=float)
    vol_ratio = ind["volume_ratio"].to_numpy(dtype=float)
    atr_at_open = ind["atr_at_open"].to_numpy(dtype=float)

    hold_max_int = int(round(hold_max))

    # Condicion de "barra de capitulacion" evaluada con datos de la propia
    # barra i (cerrada): rango expandido, cierre en tercio inferior,
    # actividad de tics decreciente frente a la barra previa.
    valid = (
        ~np.isnan(range_ratio) & ~np.isnan(close_frac) & ~np.isnan(vol_ratio)
    )
    raw_signal = np.zeros(n, dtype=bool)
    raw_signal[valid] = (
        (range_ratio[valid] > rango_mult)
        & (close_frac[valid] < 0.33)
        & (vol_ratio[valid] < 1.0)
    )

    # Entrada al ABRIR la barra siguiente (i+1) a la barra de senal (i).
    entry_signal_next_open = np.zeros(n, dtype=bool)
    entry_signal_next_open[1:] = raw_signal[:-1]

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if not np.isnan(entry_atr) and entry_atr > 0:
                target_price = entry_price + target_atr * entry_atr
                stop_price = entry_price - stop_atr * entry_atr
                hit_target = high[i] >= target_price
                hit_stop = low[i] <= stop_price
            else:
                hit_target = False
                hit_stop = False
            time_exit = bars_held >= hold_max_int

            if hit_target or hit_stop or time_exit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0
        else:
            # ATR conocido en la apertura de la barra i (de la barra i-1 cerrada)
            atr_known = atr_at_open[i]
            if entry_signal_next_open[i] and not np.isnan(atr_known) and atr_known > 0:
                entries[i] = True
                in_position = True
                entry_price = open_[i]
                entry_atr = atr_known
                bars_held = 0

    entries_s = pd.Series(entries, index=idx, dtype=bool)
    exits_s = pd.Series(exits, index=idx, dtype=bool)
    return entries_s, exits_s