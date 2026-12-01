import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_lenta": (30, 120, "int"),
    "barras_retroceso": (5, 25, "int"),
    "fraccion_retroceso": (0.0, 1.5, "float"),
    "atr_periodo": (7, 30, "int"),
    "hold_max": (10, 80, "int"),
}


def indicators(df, ventana_lenta, barras_retroceso, fraccion_retroceso, atr_periodo, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_lenta = close.rolling(ventana_lenta).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_periodo).mean()

    low_retroceso = low.rolling(barras_retroceso).min()
    high_retroceso = high.rolling(barras_retroceso).max()

    zona_entrada = low_retroceso + fraccion_retroceso * atr

    prev_close_above_prev_low = prev_close > low.shift(1)

    out = pd.DataFrame(index=df.index)
    out["sma_lenta"] = sma_lenta
    out["atr"] = atr
    out["low_retroceso"] = low_retroceso
    out["high_retroceso"] = high_retroceso
    out["zona_entrada"] = zona_entrada
    out["prev_close_above_prev_low"] = prev_close_above_prev_low.astype(float)
    out["estructura_intacta"] = (close > sma_lenta).astype(float)

    return out


def generate_signals(df, ventana_lenta, barras_retroceso, fraccion_retroceso, atr_periodo, hold_max):
    close = df["close"]

    ind = indicators(df, ventana_lenta, barras_retroceso, fraccion_retroceso, atr_periodo, hold_max)

    sma_lenta = ind["sma_lenta"]
    zona_entrada = ind["zona_entrada"]
    high_retroceso_prev = ind["high_retroceso"].shift(1)
    prev_confirm = ind["prev_close_above_prev_low"] > 0.5

    estructura_intacta = close > sma_lenta
    retroceso_somero = close <= zona_entrada

    entry_signal = estructura_intacta & retroceso_somero & prev_confirm

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target_level = np.nan

    close_vals = close.values
    sma_vals = sma_lenta.values
    high_ref_vals = high_retroceso_prev.values
    entry_sig_vals = entry_signal.values

    n = len(df)
    for i in range(n):
        if not in_position:
            if entry_sig_vals[i] and not np.isnan(sma_vals[i]) and not np.isnan(high_ref_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                target_level = high_ref_vals[i]
        else:
            bars_held = i - entry_idx
            structure_broken = (not np.isnan(sma_vals[i])) and (close_vals[i] < sma_vals[i])
            target_hit = (not np.isnan(target_level)) and (close_vals[i] > target_level)
            time_exit = bars_held >= hold_max

            if structure_broken or target_hit or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                target_level = np.nan

    return entries, exits