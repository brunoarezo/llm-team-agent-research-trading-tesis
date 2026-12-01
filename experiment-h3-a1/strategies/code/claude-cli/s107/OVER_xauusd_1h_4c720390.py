import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (15, 23, "int"),
    "hora_salida": (0, 9, "int"),
    "barras_sesion": (4, 16, "int"),
    "atr_n": (7, 30, "int"),
    "atr_mult": (1.0, 4.0, "float"),
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    r1 = high - low
    r2 = (high - prev_close).abs()
    r3 = (low - prev_close).abs()
    tr = pd.concat([r1, r2, r3], axis=1).max(axis=1)
    return tr


def indicators(df, hora_cierre, hora_salida, barras_sesion, atr_n, atr_mult):
    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    session_high = df["high"].rolling(barras_sesion, min_periods=barras_sesion).max()
    session_low = df["low"].rolling(barras_sesion, min_periods=barras_sesion).min()
    session_range = session_high - session_low

    ratio = session_range / atr

    hour = pd.Series(df.index.hour, index=df.index)
    is_close_bar = (hour == hora_cierre).astype(int)

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr,
            "session_range": session_range,
            "range_atr_ratio": ratio,
            "hour": hour,
            "is_close_bar": is_close_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_cierre, hora_salida, barras_sesion, atr_n, atr_mult):
    ind = indicators(df, hora_cierre, hora_salida, barras_sesion, atr_n, atr_mult)

    ratio_ok = ind["range_atr_ratio"] <= atr_mult
    ratio_ok = ratio_ok.fillna(False)

    entries = (ind["hour"] == hora_cierre) & ratio_ok
    entries = entries.fillna(False).astype(bool)

    hold_bars = (hora_salida - hora_cierre) % 24
    if hold_bars == 0:
        hold_bars = 24

    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits