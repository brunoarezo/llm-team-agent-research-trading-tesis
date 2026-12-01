import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "trend_n": (20, 100, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "umbral_tics": (0.3, 0.9, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, vol_n, trend_n, k_sigma, umbral_tics, hold_max):
    close = df["close"]
    volume = df["volume"]

    ret = close / close.shift(1) - 1
    sigma = ret.rolling(vol_n, min_periods=vol_n).std()
    vol_media = volume.rolling(vol_n, min_periods=vol_n).mean()
    tics_rel = volume / vol_media
    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["sigma"] = sigma
    out["tics_rel"] = tics_rel
    out["trend_ma"] = trend_ma
    out["umbral_ret"] = -k_sigma * sigma
    return out


def generate_signals(df, vol_n, trend_n, k_sigma, umbral_tics, hold_max):
    close = df["close"]
    ind = indicators(df, vol_n, trend_n, k_sigma, umbral_tics, hold_max)

    ret = ind["ret"]
    sigma = ind["sigma"]
    tics_rel = ind["tics_rel"]
    trend_ma = ind["trend_ma"]

    cond_desplazamiento = ret < (-k_sigma * sigma)
    cond_poca_actividad = tics_rel < umbral_tics
    cond_tendencia = close > trend_ma

    raw_entry = cond_desplazamiento & cond_poca_actividad & cond_tendencia
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    ref_close = np.nan  # close de la barra previa a la entrada

    close_vals = close.values
    entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if entry_vals[i] and i >= 1:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
                ref_close = close_vals[i - 1]
        else:
            bars_in_pos += 1
            recovered = close_vals[i] > ref_close
            timed_out = bars_in_pos >= hold_max
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                ref_close = np.nan

    return entries, exits