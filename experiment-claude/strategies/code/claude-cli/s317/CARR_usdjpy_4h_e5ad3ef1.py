import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_larga": (120, 300, "int"),
    "sma_corta": (10, 40, "int"),
    "atr_periodo": (7, 21, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, sma_larga, sma_corta, atr_periodo, stop_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_larga_s = close.rolling(sma_larga, min_periods=sma_larga).mean()
    sma_corta_s = close.rolling(sma_corta, min_periods=sma_corta).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_periodo, min_periods=atr_periodo).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga_s
    out["sma_corta"] = sma_corta_s
    out["atr"] = atr
    out["dist_a_sma_corta"] = close - sma_corta_s
    out["dist_a_sma_larga"] = close - sma_larga_s
    return out


def generate_signals(df, sma_larga, sma_corta, atr_periodo, stop_atr, hold_max):
    close = df["close"]
    open_ = df["open"]

    ind = indicators(df, sma_larga, sma_corta, atr_periodo, stop_atr, hold_max)
    sma_larga_s = ind["sma_larga"]
    sma_corta_s = ind["sma_corta"]
    atr = ind["atr"]

    tendencia_alcista = close > sma_larga_s
    retroceso_somero = close < sma_corta_s
    reanudacion = close > open_

    entries = (tendencia_alcista & retroceso_somero & reanudacion).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_close = np.nan

    close_vals = close.values
    sma_corta_vals = sma_corta_s.values
    atr_vals = atr.values
    entries_vals = entries.values

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_idx = i
                entry_close = close_vals[i]
            continue

        target_reanudacion = sma_corta_vals[i] + 0.25 * atr_vals[i]
        stop_nivel = entry_close - stop_atr * atr_vals[i]
        barras_transcurridas = i - entry_idx

        salida = False
        if not np.isnan(target_reanudacion) and close_vals[i] > target_reanudacion:
            salida = True
        elif not np.isnan(stop_nivel) and close_vals[i] < stop_nivel:
            salida = True
        elif barras_transcurridas >= hold_max:
            salida = True

        if salida:
            exits.iloc[i] = True
            in_position = False
            entry_idx = -1
            entry_close = np.nan

    return entries, exits