import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "z_cap": (1.0, 4.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "hold_max": (5, 60, "int"),
    "stop_sigma": (0.5, 3.0, "float"),
}


def indicators(df, vol_n, z_cap, vol_mult, hold_max, stop_sigma):
    close = df["close"]
    volume = df["volume"]

    log_ret = np.log(close / close.shift(1))

    # sigma_t: volatilidad de retornos sobre las ultimas vol_n barras
    # CERRADAS antes de la barra evaluada -> shift(1) tras el rolling.
    sigma = log_ret.rolling(vol_n, min_periods=vol_n).std().shift(1)

    # media de volumen de las ultimas vol_n barras cerradas antes de la barra evaluada
    vol_avg = volume.rolling(vol_n, min_periods=vol_n).mean().shift(1)

    z = log_ret / sigma
    vol_ratio = volume / vol_avg

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma"] = sigma
    out["z"] = z
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    return out


def generate_signals(df, vol_n, z_cap, vol_mult, hold_max, stop_sigma):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    ind = indicators(df, vol_n, z_cap, vol_mult, hold_max, stop_sigma)
    z = ind["z"]
    sigma = ind["sigma"]
    vol_ratio = ind["vol_ratio"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Condiciones sobre la barra i (capitulacion), evaluables con datos
    # disponibles al cierre de la barra i (z y vol_ratio usan solo pasado
    # + la propia barra i, que ya esta cerrada en ese momento).
    is_capitulation = (z < -z_cap) & (vol_ratio > vol_mult)

    idx = df.index

    i = 0
    in_position = False
    entry_i = None
    ref_close = None   # close previo a la barra de capitulacion (target de salida)
    stop_level = None  # nivel de invalidacion

    while i < n:
        if not in_position:
            # Se necesita barra i (capitulacion), su barra siguiente (agotamiento,
            # confirmada al cierre de esa barra siguiente) y luego se entra en la
            # apertura de la barra posterior a esa (i+2).
            if i >= 1 and i + 2 < n and bool(is_capitulation.iloc[i]):
                cap_vol = volume.iloc[i]
                next_vol = volume.iloc[i + 1]
                if pd.notna(cap_vol) and pd.notna(next_vol) and next_vol < cap_vol:
                    entry_idx = i + 2
                    entries.iloc[entry_idx] = True
                    in_position = True
                    entry_i = entry_idx
                    ref_close = close.iloc[i - 1]
                    s = sigma.iloc[i]
                    stop_level = low.iloc[i] - stop_sigma * s if pd.notna(s) else np.nan
                    i = entry_idx
                    continue
            i += 1
        else:
            bars_held = i - entry_i
            hit_target = close.iloc[i] > ref_close
            hit_stop = pd.notna(stop_level) and close.iloc[i] < stop_level
            hit_time = bars_held >= hold_max

            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_i = None
                ref_close = None
                stop_level = None
            i += 1

    return entries, exits