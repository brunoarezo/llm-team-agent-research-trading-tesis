import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drop_sigma": (1.0, 4.5, "float"),
    "vol_bars": (20, 250, "int"),
    "recover_frac": (0.3, 1.2, "float"),
    "hold_bars": (2, 24, "int"),
    "stop_sigma": (1.0, 5.0, "float"),
}


def indicators(df, drop_sigma, vol_bars, recover_frac, hold_bars, stop_sigma):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()

    # desviación típica de los retornos de las últimas vol_bars barras (sin incluir la actual)
    ret_std = ret.rolling(vol_bars, min_periods=vol_bars).std().shift(1)

    # mediana de volumen (tics) de las últimas vol_bars barras (sin incluir la actual)
    vol_median = volume.rolling(vol_bars, min_periods=vol_bars).median().shift(1)

    bar_range = (high - low)
    # posición del cierre dentro del rango high-low de la propia barra
    close_pos = (close - low) / bar_range.replace(0.0, np.nan)

    drop_score = ret / ret_std.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["ret_std"] = ret_std
    out["drop_score"] = drop_score
    out["vol_median"] = vol_median
    out["volume"] = volume
    out["bar_range"] = bar_range
    out["close_pos"] = close_pos

    return out


def generate_signals(df, drop_sigma, vol_bars, recover_frac, hold_bars, stop_sigma):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, drop_sigma, vol_bars, recover_frac, hold_bars, stop_sigma)

    cond_drop = ind["drop_score"] < -drop_sigma
    cond_vol = ind["volume"] > ind["vol_median"]
    cond_pos = ind["close_pos"] < 0.25

    signal_bar = cond_drop & cond_vol & cond_pos
    signal_bar = signal_bar.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    signal_low = np.nan
    signal_range = np.nan

    close_vals = close.values
    low_vals = low.values
    signal_vals = signal_bar.values

    for i in range(n):
        if not in_position:
            # la señal se detecta al cierre de la barra i; se entra en la apertura de la barra i+1
            if i > 0 and signal_vals[i - 1] and i + 0 < n:
                # entrar en la barra actual (apertura de la barra siguiente a la señal)
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                signal_low = low_vals[i - 1]
                signal_range = (df["high"].values[i - 1] - low_vals[i - 1])
        else:
            bars_held = i - entry_idx
            recovered_level = signal_low + recover_frac * signal_range
            cond_recover = close_vals[i] >= recovered_level
            cond_time = bars_held >= hold_bars
            cond_stop = False
            std_at_entry = ind["ret_std"].values[entry_idx] if entry_idx < len(ind) else np.nan
            if not np.isnan(std_at_entry) and std_at_entry > 0:
                stop_price = entry_price * (1 - stop_sigma * std_at_entry)
                cond_stop = close_vals[i] < stop_price

            if cond_recover or cond_time or cond_stop:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                signal_low = np.nan
                signal_range = np.nan

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits