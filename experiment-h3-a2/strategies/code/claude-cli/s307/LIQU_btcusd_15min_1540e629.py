import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caida": (4, 16, "int"),
    "vol_n": (30, 120, "int"),
    "z": (1.2, 3.0, "float"),
    "rechazo": (0.1, 0.6, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_caida, vol_n, z, rechazo, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret_n = (close - close.shift(n_caida)) / close.shift(n_caida)
    ret_1 = close.pct_change()
    sigma_1 = ret_1.rolling(vol_n).std()
    sigma_n = sigma_1 * np.sqrt(n_caida)

    rango = (high - low).replace(0, np.nan)
    pos_cierre = (close - low) / rango

    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex):
        idx = pd.to_datetime(idx)
    dow = pd.Series(idx.dayofweek, index=df.index)
    hour = pd.Series(idx.hour, index=df.index)

    es_finde = (dow == 5) | (dow == 6)
    es_noche_habil = (~es_finde) & ((hour >= 22) | (hour < 6))
    ventana_libro_fino = (es_finde | es_noche_habil).astype(float)

    sma_vol = close.rolling(vol_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["sigma_n"] = sigma_n
    out["umbral_caida"] = -z * sigma_n
    out["pos_cierre"] = pos_cierre
    out["ventana_libro_fino"] = ventana_libro_fino
    out["sma_vol"] = sma_vol
    return out


def generate_signals(df, n_caida, vol_n, z, rechazo, hold_max):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, n_caida, vol_n, z, rechazo, hold_max)

    cond_caida = ind["ret_n"] < ind["umbral_caida"]
    cond_absorcion = ind["pos_cierre"] > rechazo
    cond_ventana = ind["ventana_libro_fino"] > 0.5

    entries = (cond_caida & cond_absorcion & cond_ventana).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    low_vals = low.to_numpy()
    sma_vals = ind["sma_vol"].to_numpy()

    last_exit_covered = -1
    for i in entry_idx:
        if i <= last_exit_covered:
            continue
        entry_low = low_vals[i]
        end = min(i + hold_max, n - 1)
        exit_pos = end
        for j in range(i + 1, end + 1):
            c = close_vals[j]
            recupera_media = (not np.isnan(sma_vals[j])) and c >= sma_vals[j]
            cascada_continua = c < entry_low
            if recupera_media or cascada_continua:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True
        last_exit_covered = exit_pos

    return entries, exits