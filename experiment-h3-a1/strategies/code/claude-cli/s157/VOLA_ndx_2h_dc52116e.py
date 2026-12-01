import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# Prima de volatilidad con cola acotada por doble stop
# Compra tras un cierre de capitulacion (cuerpo bajista >= k_entrada*ATR y
# cierre en el minimo de las ultimas n_min barras) y sale por objetivo
# simetrico de ATR, stop duro simetrico de ATR o por tiempo maximo en barras.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),        # periodo del ATR (True Range suavizado)
    "k_entrada": (0.5, 3.0, "float"),  # umbral de capitulacion en multiplos de ATR
    "n_min": (3, 15, "int"),        # ventana para exigir minimo local de cierres
    "k_salida": (0.5, 3.0, "float"),   # distancia simetrica (objetivo y stop) en ATR
    "max_barras": (5, 60, "int"),   # barras maximas en posicion antes de salir
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, n_atr, k_entrada, n_min, k_salida, max_barras):
    n_atr = int(n_atr)
    n_min = int(n_min)

    true_range = _true_range(df)
    atr = true_range.rolling(window=n_atr, min_periods=n_atr).mean()

    body = df["close"] - df["open"]
    rolling_min_close = df["close"].rolling(window=n_min, min_periods=n_min).min()
    entry_threshold = -float(k_entrada) * atr

    out = pd.DataFrame(index=df.index)
    out["true_range"] = true_range
    out["atr"] = atr
    out["body"] = body
    out["rolling_min_close"] = rolling_min_close
    out["entry_threshold"] = entry_threshold
    out["dist_to_min"] = df["close"] - rolling_min_close
    return out


def generate_signals(df, n_atr, k_entrada, n_min, k_salida, max_barras):
    n_atr = int(n_atr)
    n_min = int(n_min)
    max_barras = int(max_barras)
    k_entrada = float(k_entrada)
    k_salida = float(k_salida)

    ind = indicators(df, n_atr, k_entrada, n_min, k_salida, max_barras)

    close = df["close"]
    atr = ind["atr"]
    body = ind["body"]
    rolling_min_close = ind["rolling_min_close"]

    raw_entry = (body < -k_entrada * atr) & (close <= rolling_min_close)
    raw_entry = raw_entry.fillna(False).astype(bool)

    # Copias explicitas en numpy: con pandas en modo copy-on-write, .values /
    # .to_numpy(copy=False) puede devolver un array de solo lectura. Forzamos
    # copy=True para poder mutar arrays propios sin tocar los del DataFrame.
    close_arr = close.to_numpy(dtype=float, copy=True)
    atr_arr = atr.to_numpy(dtype=float, copy=True)
    raw_entry_arr = raw_entry.to_numpy(dtype=bool, copy=True)

    n = len(df)
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            price = close_arr[i]
            target = entry_price + k_salida * entry_atr
            stop = entry_price - k_salida * entry_atr
            if price >= target or price <= stop or bars_held >= max_barras:
                exits_out[i] = True
                in_position = False
                entry_price = 0.0
                entry_atr = 0.0
                bars_held = 0
        else:
            atr_val = atr_arr[i]
            if raw_entry_arr[i] and not np.isnan(atr_val) and atr_val > 0.0:
                in_position = True
                entry_price = close_arr[i]
                entry_atr = atr_val
                bars_held = 0
                entries_out[i] = True

    entries = pd.Series(entries_out, index=df.index, dtype=bool)
    exits = pd.Series(exits_out, index=df.index, dtype=bool)
    return entries, exits