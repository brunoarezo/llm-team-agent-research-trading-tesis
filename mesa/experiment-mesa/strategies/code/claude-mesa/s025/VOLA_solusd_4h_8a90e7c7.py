import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "c": (0.5, 1.0, "float"),
    "N": (15, 70, "int"),
    "h": (3, 10, "int"),
}


def indicators(df, c, N, h):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = (high - low) / close

    # mediana de tr sobre N barras terminando en t-3 (estrictamente antes del bloque de compresion)
    med_tr = tr.shift(3).rolling(window=N, min_periods=N).median()

    tr1 = tr.shift(1)  # tr(t-1)
    tr2 = tr.shift(2)  # tr(t-2)

    high1 = high.shift(1)
    high2 = high.shift(2)
    low1 = low.shift(1)
    low2 = low.shift(2)

    max_high_block = pd.concat([high1, high2], axis=1).max(axis=1)
    min_low_block = pd.concat([low1, low2], axis=1).min(axis=1)

    compressed = (tr1 < c * med_tr) & (tr2 < c * med_tr)
    breakout_up = close > max_high_block

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["tr1"] = tr1
    out["tr2"] = tr2
    out["med_tr"] = med_tr
    out["max_high_block"] = max_high_block
    out["min_low_block"] = min_low_block
    out["compressed"] = compressed.astype(float)
    out["breakout_up"] = breakout_up.astype(float)
    out["hour"] = df.index.hour.astype(float)

    return out


def generate_signals(df, c, N, h):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    idx = df.index
    n = len(df)

    tr = (high - low) / close
    med_tr = tr.shift(3).rolling(window=N, min_periods=N).median()
    tr1 = tr.shift(1)
    tr2 = tr.shift(2)
    high1 = high.shift(1)
    high2 = high.shift(2)
    low1 = low.shift(1)
    low2 = low.shift(2)

    max_high_block = pd.concat([high1, high2], axis=1).max(axis=1)
    min_low_block = pd.concat([low1, low2], axis=1).min(axis=1)

    compressed = (tr1 < c * med_tr) & (tr2 < c * med_tr)
    breakout_up = close > max_high_block
    raw_signal = (compressed & breakout_up).fillna(False)

    hours = idx.hour

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    in_position = False
    entry_bar = None
    stop_level = None
    pending_entry = False  # senal de entrada valida esperando barra hour=4 (diferida desde hour=0)
    pending_exit = False   # salida pendiente de diferir desde hour=0

    for i in range(n):
        h_now = hours[i]

        # --- gestion de salidas pendientes diferidas desde hour=0 ---
        if pending_exit:
            if h_now == 0:
                # seguir esperando a la siguiente barra hour=4
                pass
            else:
                exits.iloc[i] = True
                in_position = False
                entry_bar = None
                stop_level = None
                pending_exit = False
                # no seguir evaluando mas logica de salida en esta barra
                # pero si podria haber nueva entrada pendiente tambien; se evalua abajo
        # --- gestion de entradas pendientes diferidas desde hour=0 ---
        if pending_entry and not in_position:
            if h_now == 0:
                pass
            else:
                if close.iloc[i] > max_high_block.iloc[i - 1] if i > 0 else False:
                    # condicion de precio reconfirmada usando el bloque de compresion original (guardado)
                    pass
                entries.iloc[i] = True
                in_position = True
                entry_bar = i
                stop_level = pending_entry_stop
                pending_entry = False

        if in_position and not pending_exit:
            bars_held = i - entry_bar
            stop_hit = close.iloc[i] < stop_level
            time_exit = bars_held >= h
            if stop_hit or time_exit:
                if h_now == 0:
                    pending_exit = True
                else:
                    exits.iloc[i] = True
                    in_position = False
                    entry_bar = None
                    stop_level = None

        if not in_position and not pending_entry and not entries.iloc[i]:
            if raw_signal.iloc[i]:
                if h_now == 0:
                    pending_entry = True
                    pending_entry_stop = min_low_block.iloc[i]
                else:
                    entries.iloc[i] = True
                    in_position = True
                    entry_bar = i
                    stop_level = min_low_block.iloc[i]

    return entries, exits