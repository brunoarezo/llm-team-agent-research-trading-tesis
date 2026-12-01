import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_caida": (2, 10, "int"),
    "caida_min": (0.01, 0.08, "float"),
    "vol_ratio_max": (0.3, 1.5, "float"),
    "hold_max": (5, 40, "int"),
}

_LOOKBACK = 96


def indicators(df, n_caida, caida_min, vol_ratio_max, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # (1) retorno acumulado de las ultimas n_caida barras cerradas (solo pasado)
    ret_n = close / close.shift(n_caida) - 1.0

    # (2) cuantas de las ultimas n_caida barras cierran por debajo de su apertura
    bajista = (close < open_).astype(float)
    down_count = bajista.rolling(n_caida, min_periods=n_caida).sum()

    # (3) volumen medio de tics de esas n_caida barras vs media de 96 barras
    vol_avg_n = volume.rolling(n_caida, min_periods=n_caida).mean()
    vol_avg_96 = volume.rolling(_LOOKBACK, min_periods=_LOOKBACK).mean()
    vol_ratio = vol_avg_n / vol_avg_96

    # (4) posicion del cierre dentro del rango de las ultimas 96 barras (incluye la actual, sin futuro)
    high_96 = high.rolling(_LOOKBACK, min_periods=_LOOKBACK).max()
    low_96 = low.rolling(_LOOKBACK, min_periods=_LOOKBACK).min()
    rango_96 = (high_96 - low_96).replace(0, np.nan)
    pos_en_rango = (close - low_96) / rango_96

    # media movil simple de n_caida barras del cierre, usada para la salida (reposicion de profundidad)
    sma_n = close.rolling(n_caida, min_periods=n_caida).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["down_count"] = down_count
    out["vol_ratio"] = vol_ratio
    out["pos_en_rango"] = pos_en_rango
    out["sma_n"] = sma_n
    out["high_96"] = high_96
    out["low_96"] = low_96
    return out


def generate_signals(df, n_caida, caida_min, vol_ratio_max, hold_max):
    close = df["close"]

    ind = indicators(df, n_caida, caida_min, vol_ratio_max, hold_max)

    cond_caida = ind["ret_n"] <= -caida_min
    cond_extension_ordenada = ind["down_count"] >= (n_caida - 1)
    cond_vol_bajo = ind["vol_ratio"] <= vol_ratio_max
    cond_tercio_inferior = ind["pos_en_rango"] <= (1.0 / 3.0)

    entries = (
        cond_caida
        & cond_extension_ordenada
        & cond_vol_bajo
        & cond_tercio_inferior
    ).fillna(False)

    entries = entries & entries.shift(1).fillna(False).eq(False)

    # --- salida: reposicion de profundidad (cierre supera la SMA de n_caida) o hold_max barras ---
    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.where(entries.values)[0]

    close_vals = close.values
    sma_vals = ind["sma_n"].values

    for i in entry_idx:
        limite = min(i + hold_max, n - 1)
        salida_hecha = False
        for j in range(i + 1, limite + 1):
            if not np.isnan(sma_vals[j]) and close_vals[j] > sma_vals[j]:
                exits.iloc[j] = True
                salida_hecha = True
                break
        if not salida_hecha:
            exits.iloc[limite] = True

    return entries, exits