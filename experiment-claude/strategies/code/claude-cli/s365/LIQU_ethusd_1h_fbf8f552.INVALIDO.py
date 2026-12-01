import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_pct": (0.01, 0.08, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "vol_len": (10, 50, "int"),
    "agotamiento_frac": (0.2, 0.6, "float"),
    "hold_max": (3, 48, "int"),
}


def indicators(df, caida_pct, vol_mult, vol_len, agotamiento_frac, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    ret = close / open_ - 1.0

    # Media móvil de volumen usando solo barras pasadas (excluye la barra actual)
    # para no mezclar el propio volumen de expansión dentro de su referencia.
    vol_ma_prev = volume.rolling(vol_len, min_periods=vol_len).mean().shift(1)
    vol_ratio = volume / vol_ma_prev

    rng = (high - low).replace(0.0, np.nan)
    close_pos = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_ma_prev"] = vol_ma_prev
    out["vol_ratio"] = vol_ratio
    out["close_pos"] = close_pos
    out["caida_pct_umbral"] = -caida_pct
    out["vol_mult_umbral"] = vol_mult
    out["agotamiento_umbral"] = agotamiento_frac
    return out


def generate_signals(df, caida_pct, vol_mult, vol_len, agotamiento_frac, hold_max):
    ind = indicators(df, caida_pct, vol_mult, vol_len, agotamiento_frac, hold_max)
    open_ = df["open"]
    close = df["close"]

    ret = ind["ret"]
    vol_ratio = ind["vol_ratio"]
    close_pos = ind["close_pos"]

    cond_caida = ret < -caida_pct
    cond_expansion = vol_ratio > vol_mult
    cond_agotamiento = close_pos > agotamiento_frac

    entries = (cond_caida & cond_expansion & cond_agotamiento).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    open_vals = open_.to_numpy()

    for i in entry_idx:
        entry_open = open_vals[i]
        limit = min(i + hold_max, n - 1)
        exit_pos = limit  # por defecto, salida forzada por tiempo máximo
        for j in range(i + 1, limit + 1):
            if close_vals[j] > entry_open:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits