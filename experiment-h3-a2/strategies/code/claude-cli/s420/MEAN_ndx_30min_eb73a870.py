import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_atr": (0.3, 3.0, "float"),
    "pct_rango": (0.4, 0.95, "float"),
    "ventana_media": (10, 100, "int"),
    "hold_bars": (1, 20, "int"),
}


def indicators(df, umbral_atr, pct_rango, ventana_media, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR(20) y media calculados con datos hasta la barra anterior (shift(1))
    atr = tr.rolling(window=20, min_periods=20).mean().shift(1)
    sma = close.rolling(window=ventana_media, min_periods=ventana_media).mean().shift(1)

    low_open_ret = (low - open_) / atr

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    below_sma = close < sma

    out = pd.DataFrame(
        {
            "atr": atr,
            "sma": sma,
            "low_open_ret": low_open_ret,
            "close_pos_in_range": close_pos_in_range,
            "below_sma": below_sma.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_atr, pct_rango, ventana_media, hold_bars):
    ind = indicators(df, umbral_atr, pct_rango, ventana_media, hold_bars)

    cond_caida = ind["low_open_ret"] < -umbral_atr
    cond_cierre_fuerte = ind["close_pos_in_range"] > pct_rango
    cond_bajo_media = df["close"] < ind["sma"]

    entries = (cond_caida & cond_cierre_fuerte & cond_bajo_media).fillna(False)

    # Salida (b): el cierre supera la media móvil
    exit_media = (df["close"] > ind["sma"]).fillna(False)

    # Salida (a): hold_bars barras desde la entrada (sin solaparse con lookahead,
    # se marca la salida en la barra que ocurre exactamente hold_bars después
    # de cada entrada registrada en el pasado)
    exit_hold = entries.shift(hold_bars).fillna(False).astype(bool)

    exits = (exit_media | exit_hold).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits