import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "m": (6, 16, "int"),
    "p": (1, 4, "int"),
    "hold": (5, 9, "int"),
}

BAND_MULT = 1.5
ATR_LEN = 20
HARD_STOP_BARS = 14


def _true_range_pct(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        (df["high"] - df["low"]),
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return (tr / df["close"]) * 100.0


def indicators(df, m, p, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    tr_pct = _true_range_pct(df)
    atr20_pct = tr_pct.rolling(ATR_LEN, min_periods=ATR_LEN).mean()

    # El techo H se mide sobre las m barras que terminan p barras antes de t.
    # Eso equivale a tomar el max de high sobre ventana m, desplazado p barras atras.
    roof_raw = high.rolling(m, min_periods=m).max()
    roof = roof_raw.shift(p)

    # ATR20 tal como lo requiere la entrada: calculado hasta t-p-1, es decir
    # desplazado p barras (sin usar informacion de la barra actual ni futura).
    atr_shifted = atr20_pct.shift(p)

    band_pct = BAND_MULT * atr_shifted * math.sqrt(p)
    band_abs = roof * (band_pct / 100.0)
    threshold = roof - band_abs

    # Repisa: las p barras t-p .. t-1
    repisa_high_max = high.rolling(p, min_periods=p).max().shift(1)
    repisa_low_min = low.rolling(p, min_periods=p).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr20_pct"] = atr20_pct
    out["roof"] = roof
    out["band_pct"] = band_pct
    out["threshold"] = threshold
    out["repisa_high_max"] = repisa_high_max
    out["repisa_low_min"] = repisa_low_min
    out["close"] = close
    out["open"] = open_
    return out


def generate_signals(df, m, p, hold):
    ind = indicators(df, m, p, hold)

    close = df["close"]
    open_ = df["open"]

    roof = ind["roof"]
    threshold = ind["threshold"]
    repisa_high_max = ind["repisa_high_max"]
    repisa_low_min = ind["repisa_low_min"]

    cond_no_breakout = repisa_high_max < roof
    cond_low_above_band = repisa_low_min > threshold
    cond_close_breaks = (close > roof) & (close > open_)

    if hasattr(df.index, "hour"):
        hour = pd.Series(df.index.hour, index=df.index)
    else:
        hour = pd.Series(pd.to_datetime(df.index).hour, index=df.index)
    cond_not_midnight = hour != 0

    entry_signal = (
        cond_no_breakout
        & cond_low_above_band
        & cond_close_breaks
        & cond_not_midnight
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    threshold_vals = threshold.values
    close_vals = close.values
    hour_vals = hour.values
    entry_signal_vals = entry_signal.values

    in_position = False
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
        else:
            bars_since_entry = i - entry_idx
            exit_now = False

            # (a) salida por tiempo
            if bars_since_entry >= hold:
                exit_now = True

            # (b) invalidacion: close cae por debajo del umbral escalado
            thr = threshold_vals[i]
            if not exit_now and not np.isnan(thr) and close_vals[i] < thr:
                exit_now = True

            # (c) tope duro
            if not exit_now and bars_since_entry >= HARD_STOP_BARS:
                exit_now = True

            if exit_now:
                # posponer si la barra de salida es 00:00
                if hour_vals[i] == 0 and i + 1 < n:
                    continue
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1

    return entries, exits