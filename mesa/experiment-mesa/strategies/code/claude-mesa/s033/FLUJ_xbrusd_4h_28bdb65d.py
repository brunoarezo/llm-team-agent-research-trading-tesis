import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w": (8, 28, "int"),
    "ov_min": (0.08, 0.32, "float"),
}

def _atr20(df):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window=20, min_periods=20).mean()

def _hour_ok(df):
    idx = df.index
    hours = pd.Index(idx).to_series(index=idx).apply(lambda ts: ts.hour)
    return hours.isin([12, 16, 20])

def indicators(df, w, ov_min):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    atr20 = _atr20(df)
    # ATR calculado hasta la barra anterior a la ventana (es decir, hasta t-w)
    atr_ref = atr20.shift(w)

    close_shift_w = close.shift(w)
    magnitude_level = close_shift_w + 1.25 * atr_ref
    magnitude_ok = (close >= magnitude_level).astype(float)

    high_prev = high.shift(1)
    low_prev = low.shift(1)
    inter_high = pd.concat([high, high_prev], axis=1).min(axis=1)
    inter_low = pd.concat([low, low_prev], axis=1).max(axis=1)
    union_high = pd.concat([high, high_prev], axis=1).max(axis=1)
    union_low = pd.concat([low, low_prev], axis=1).min(axis=1)

    overlap_num = (inter_high - inter_low).clip(lower=0)
    union_range = union_high - union_low
    ov = np.where(union_range > 0, overlap_num / union_range, 0.0)
    ov = pd.Series(ov, index=df.index)
    # ov_i requiere la barra previa; en la primera barra del dataset no existe
    ov.iloc[0] = np.nan

    # media de ov_i sobre la ventana de las últimas w barras (w-1 pares de solapamiento
    # dentro de la ventana, usando también la barra justo anterior a la ventana para el
    # primer par, como indica la definición de "pares contiguos i-1,i de la ventana")
    ov_mean = ov.rolling(window=w, min_periods=w).mean()

    texture_ok = (ov_mean >= ov_min).astype(float)

    atr_entry_ref = atr20  # ATR de la barra de entrada, usado en las salidas

    out = pd.DataFrame({
        "atr20": atr20,
        "magnitude_level": magnitude_level,
        "close_minus_level": close - magnitude_level,
        "ov_mean": ov_mean,
        "ov_min_threshold": pd.Series(ov_min, index=df.index),
        "magnitude_ok": magnitude_ok,
        "texture_ok": texture_ok,
        "atr_entry_ref": atr_entry_ref,
    }, index=df.index)

    return out

def generate_signals(df, w, ov_min):
    ind = indicators(df, w, ov_min)

    close = df["close"]
    n = len(df)

    magnitude_ok = ind["magnitude_ok"].fillna(0).astype(bool)
    texture_ok = ind["texture_ok"].fillna(0).astype(bool)
    atr20 = ind["atr20"]

    hour_ok = _hour_ok(df)

    raw_signal = magnitude_ok & texture_ok

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    entry_price = None
    entry_atr = None
    pending_entry_signal = False
    pending_exit_signal = False

    close_vals = close.values
    hour_ok_vals = hour_ok.values
    raw_signal_vals = raw_signal.values
    atr20_vals = atr20.values

    for i in range(n):
        # Ejecutar en la apertura de esta barra si es operable y hay orden pendiente
        if hour_ok_vals[i]:
            if pending_entry_signal and not in_position:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i] if False else None
                pending_entry_signal = False
            if pending_exit_signal and in_position:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                entry_price = None
                entry_atr = None
                pending_exit_signal = False

        # La orden de entrada se ejecuta en la APERTURA, usamos open como precio real
        # (el bucle usa close para señal y open para ejecución vía entries/exits en el motor)

        # Tras ejecutar entrada, fijar precio y atr de entrada usando open de esta barra
        if entries.iloc[i]:
            entry_price = df["open"].iloc[i]
            entry_atr = atr20_vals[i] if not math.isnan(atr20_vals[i]) else atr20_vals[i]
            entry_idx = i

        # Evaluar señal de entrada a CIERRE de esta barra (si no hay posición y no hay pendiente)
        if not in_position and not pending_entry_signal:
            if raw_signal_vals[i]:
                pending_entry_signal = True

        # Evaluar salidas a CIERRE de esta barra si hay posición abierta
        if in_position and not pending_exit_signal and entry_idx is not None:
            bars_held = i - entry_idx
            exit_reason = False

            if bars_held >= 13:
                exit_reason = True

            if entry_atr is not None and not math.isnan(entry_atr):
                stop_level = entry_price - 2.0 * entry_atr
                target_level = entry_price + 1.5 * entry_atr
                if close_vals[i] < stop_level:
                    exit_reason = True
                if close_vals[i] > target_level:
                    exit_reason = True

            if exit_reason:
                pending_exit_signal = True

    return entries, exits