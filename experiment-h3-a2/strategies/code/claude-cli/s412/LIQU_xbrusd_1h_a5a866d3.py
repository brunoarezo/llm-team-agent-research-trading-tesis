import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caida": (3, 8, "int"),
    "umbral_atr": (1.0, 4.0, "float"),
    "hold_bars": (2, 16, "int"),
    "take_atr": (0.5, 2.5, "float"),
    "vol_min_bps": (10, 60, "int"),
}


def _atr(df, periodo=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=periodo, min_periods=periodo).mean()
    return atr


def indicators(df, n_caida, umbral_atr, hold_bars, take_atr, vol_min_bps):
    eps = 1e-12
    close = df["close"]
    high = df["high"]
    low = df["low"]

    atr = _atr(df, 14)

    caida_acum = (close.shift(n_caida) - close) / (atr + eps)

    close_desc = (close < close.shift(1)).astype(int)
    n_desc = close_desc.rolling(window=n_caida, min_periods=n_caida).sum()

    pos_en_rango = (close - low) / (high - low + eps)

    vol_bps = (atr / (close + eps)) * 10000.0

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["caida_acum_atr"] = caida_acum
    out["n_desc"] = n_desc
    out["pos_en_rango"] = pos_en_rango
    out["vol_bps"] = vol_bps
    return out


def generate_signals(df, n_caida, umbral_atr, hold_bars, take_atr, vol_min_bps):
    eps = 1e-12
    close = df["close"]
    low = df["low"]

    ind = indicators(df, n_caida, umbral_atr, hold_bars, take_atr, vol_min_bps)
    atr = ind["atr"]
    caida_acum = ind["caida_acum_atr"]
    n_desc = ind["n_desc"]
    pos_en_rango = ind["pos_en_rango"]
    vol_bps = ind["vol_bps"]

    cond_caida = caida_acum >= umbral_atr
    cond_persistente = n_desc >= (n_caida - 1)
    cond_absorcion = pos_en_rango >= 0.5
    cond_vol = vol_bps >= vol_min_bps

    señal_base = cond_caida & cond_persistente & cond_absorcion & cond_vol
    señal_base = señal_base.fillna(False)

    # La entrada ocurre en la apertura de t+1: desplazamos la señal una barra.
    entries = señal_base.shift(1).fillna(False).astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())

    close_arr = close.to_numpy(dtype=float)
    low_arr = low.to_numpy(dtype=float)
    atr_arr = atr.to_numpy(dtype=float)

    for i in entry_idx:
        atr_entrada = atr_arr[i]
        low_entrada = low_arr[i]
        close_entrada = close_arr[i]

        if np.isnan(atr_entrada):
            continue

        take_level = close_entrada + take_atr * atr_entrada
        stop_level = low_entrada - 1.0 * atr_entrada

        limite = min(i + hold_bars, n - 1)
        exit_idx = limite  # por defecto: límite de tiempo

        for j in range(i + 1, limite + 1):
            c = close_arr[j]
            if c >= take_level or c <= stop_level:
                exit_idx = j
                break

        exits.iloc[exit_idx] = True

    return entries, exits