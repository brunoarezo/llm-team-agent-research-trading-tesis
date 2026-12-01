import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_larga": (60, 220, "int"),
    "n_atr": (7, 28, "int"),
    "retro_min": (0.2, 1.2, "float"),
    "retro_max": (1.3, 3.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_larga, n_atr, retro_min, retro_max, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_larga = close.rolling(n_larga, min_periods=n_larga).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    n_ref = max(int(n_larga // 2), 1)
    max_close_ref = close.rolling(n_ref, min_periods=n_ref).max()

    retroceso_atr = (max_close_ref - close) / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["atr"] = atr
    out["max_close_ref"] = max_close_ref
    out["retroceso_atr"] = retroceso_atr
    out["estructura_alcista"] = close > sma_larga
    return out


def generate_signals(df, n_larga, n_atr, retro_min, retro_max, hold_max):
    close = df["close"]
    ind = indicators(df, n_larga, n_atr, retro_min, retro_max, hold_max)

    estructura_alcista = ind["estructura_alcista"]
    retroceso_atr = ind["retroceso_atr"]
    sma_larga = ind["sma_larga"]
    max_close_ref = ind["max_close_ref"]

    condicion_entrada = (
        estructura_alcista
        & (retroceso_atr >= retro_min)
        & (retroceso_atr <= retro_max)
    ).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    sma_vals = sma_larga.to_numpy()
    ref_vals = max_close_ref.to_numpy()
    cond_vals = condicion_entrada.to_numpy()

    en_posicion = False
    ref_actual = np.nan
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            if cond_vals[i]:
                entries[i] = True
                en_posicion = True
                ref_actual = ref_vals[i]
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            salida = False
            if not np.isnan(ref_actual) and close_vals[i] > ref_actual:
                salida = True
            elif not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]:
                salida = True
            elif barras_en_posicion >= hold_max:
                salida = True

            if salida:
                exits[i] = True
                en_posicion = False
                ref_actual = np.nan
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits