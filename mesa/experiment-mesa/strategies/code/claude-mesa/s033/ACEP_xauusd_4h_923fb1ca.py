import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n": (8, 16, "int"),
    "ov_min": (0.28, 0.48, "float"),
    "hold": (4, 14, "int"),
}


def _atr(df, period=20):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def indicators(df, n, ov_min, hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    atr20 = _atr(df, 20)
    # ATR calculado hasta la barra anterior a la ventana, sin solaparla:
    # para la ventana que termina en la barra actual (longitud n), usamos
    # el ATR evaluado n barras atrás.
    atr_pre_window = atr20.shift(n)

    mag = close - close.shift(n)
    magnitud_ok = mag >= 0.8 * atr_pre_window

    prev_high = high.shift(1)
    prev_low = low.shift(1)
    inter_high = pd.concat([high, prev_high], axis=1).min(axis=1)
    inter_low = pd.concat([low, prev_low], axis=1).max(axis=1)
    union_high = pd.concat([high, prev_high], axis=1).max(axis=1)
    union_low = pd.concat([low, prev_low], axis=1).min(axis=1)

    denom = union_high - union_low
    numer = (inter_high - inter_low).clip(lower=0)
    solape = numer / denom
    solape = solape.where(denom != 0, 0.0)

    ov = solape.rolling(n - 1).mean()

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["atr_pre_window"] = atr_pre_window
    out["mag"] = mag
    out["ov"] = ov
    out["magnitud_ok"] = magnitud_ok.astype(float)
    out["ov_ok"] = (ov >= ov_min).astype(float)
    return out


def generate_signals(df, n, ov_min, hold):
    close = df["close"]
    atr20 = _atr(df, 20)
    atr_pre_window = atr20.shift(n)

    mag = close - close.shift(n)
    magnitud_ok = mag >= 0.8 * atr_pre_window

    high = df["high"]
    low = df["low"]
    prev_high = high.shift(1)
    prev_low = low.shift(1)
    inter_high = pd.concat([high, prev_high], axis=1).min(axis=1)
    inter_low = pd.concat([low, prev_low], axis=1).max(axis=1)
    union_high = pd.concat([high, prev_high], axis=1).max(axis=1)
    union_low = pd.concat([low, prev_low], axis=1).min(axis=1)

    denom = union_high - union_low
    numer = (inter_high - inter_low).clip(lower=0)
    solape = numer / denom
    solape = solape.where(denom != 0, 0.0)

    ov = solape.rolling(n - 1).mean()
    ov_ok = ov >= ov_min

    raw_signal = magnitud_ok & ov_ok
    raw_signal = raw_signal.fillna(False)

    n_rows = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    stop_atr_at_entry = None

    for i in range(n_rows):
        if in_position:
            close_i = close.iloc[i]
            bars_held = i - entry_idx

            risk_triggered = False
            if stop_atr_at_entry is not None and not pd.isna(stop_atr_at_entry):
                entry_price = close.iloc[entry_idx - 1] if entry_idx > 0 else close.iloc[entry_idx]
                # precio de entrada = apertura de la barra entry_idx; usamos
                # el open real guardado al momento de la entrada
                pass

            # Evaluamos salidas al cierre de la barra i (ya en posición)
            time_exit = bars_held >= hold
            price_entry = entry_price_value
            stop_level = price_entry - 2.0 * stop_atr_at_entry
            risk_exit = close_i <= stop_level

            if time_exit or risk_exit:
                if i + 1 < n_rows:
                    exits.iloc[i + 1] = True
                in_position = False
                entry_idx = None
                stop_atr_at_entry = None
                entry_price_value = None
            continue

        if raw_signal.iloc[i]:
            if i + 1 < n_rows:
                entries.iloc[i + 1] = True
                in_position = True
                entry_idx = i + 1
                entry_price_value = df["open"].iloc[i + 1]
                # ATR congelado en la barra anterior a la entrada (barra i,
                # que es la barra de señal, anterior a la de ejecución)
                stop_atr_at_entry = atr20.iloc[i]

    return entries, exits