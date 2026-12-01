import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (10, 60, "int"),
    "k_rango": (1.5, 4.0, "float"),
    "k_vol": (1.0, 3.0, "float"),
    "tercio": (0.15, 0.45, "float"),
    "hold_max": (3, 48, "int"),
}


def indicators(df, n_atr, k_rango, k_vol, tercio, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    rango_rel = (high - low) / close
    rango_rel_media = rango_rel.rolling(n_atr, min_periods=n_atr).mean().shift(1)

    vol_media = volume.rolling(n_atr, min_periods=n_atr).mean().shift(1)

    rango_barra = (high - low).replace(0, np.nan)
    pos_cierre = (close - low) / rango_barra

    retorno_barra = close - open_

    out = pd.DataFrame(index=df.index)
    out["rango_rel"] = rango_rel
    out["rango_rel_media"] = rango_rel_media
    out["ratio_rango"] = rango_rel / rango_rel_media
    out["pos_cierre"] = pos_cierre
    out["volume"] = volume
    out["vol_media"] = vol_media
    out["ratio_vol"] = volume / vol_media
    out["retorno_barra"] = retorno_barra
    out["high_barra"] = high
    return out


def generate_signals(df, n_atr, k_rango, k_vol, tercio, hold_max):
    ind = indicators(df, n_atr, k_rango, k_vol, tercio, hold_max)

    cond_rango = ind["rango_rel"] > (k_rango * ind["rango_rel_media"])
    cond_cierre = ind["pos_cierre"] < tercio
    cond_vol = ind["volume"] > (k_vol * ind["vol_media"])
    cond_retorno = ind["retorno_barra"] < 0

    capitulacion = cond_rango & cond_cierre & cond_vol & cond_retorno
    capitulacion = capitulacion.fillna(False)

    entries = capitulacion.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_vals = df["high"].to_numpy()
    close_vals = df["close"].to_numpy()

    in_position = False
    entry_pos = -1
    entry_high = np.nan

    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_pos = i
                entry_high = high_vals[i - 1] if i - 1 >= 0 else high_vals[i]
        else:
            bars_held = i - entry_pos
            recovered = close_vals[i] > entry_high
            timed_out = bars_held >= hold_max
            if recovered or timed_out:
                exits_arr[i] = True
                in_position = False
                entry_pos = -1
                entry_high = np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits