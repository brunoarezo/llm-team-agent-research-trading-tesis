import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drop_atr": (1.0, 4.0, "float"),
    "tick_mult": (1.0, 3.0, "float"),
    "beta_desprop": (1.0, 3.0, "float"),
    "atr_n": (10, 60, "int"),
    "hold_max": (5, 60, "int"),
}


def _base_series(df_a, df_b, atr_n):
    """df_a = gbpjpy (pata operada), df_b = audjpy (solo filtro)."""
    g = df_a
    a = df_b.reindex(df_a.index).ffill()

    open_g = g["open"]
    high_g = g["high"]
    low_g = g["low"]
    close_g = g["close"]
    volume_g = g["volume"]

    open_a = a["open"]
    close_a = a["close"]

    ret_g = np.log(close_g / open_g)
    ret_a = np.log(close_a / open_a)

    tr_g = high_g - low_g
    # ATR y media de volumen calculadas SOLO con barras anteriores (shift(1)):
    # así la propia barra extrema no contamina su línea base de "normalidad".
    atr_g = tr_g.rolling(atr_n, min_periods=atr_n).mean().shift(1)
    vol_ma_g = volume_g.rolling(100, min_periods=100).mean().shift(1)

    drop_body = open_g - close_g
    drop_ratio = drop_body / atr_g
    vol_ratio = volume_g / vol_ma_g
    desprop = ret_g - ret_a  # se compara luego contra beta_desprop

    return {
        "open_g": open_g,
        "high_g": high_g,
        "low_g": low_g,
        "close_g": close_g,
        "volume_g": volume_g,
        "ret_g": ret_g,
        "ret_a": ret_a,
        "atr_g": atr_g,
        "vol_ma_g": vol_ma_g,
        "drop_body": drop_body,
        "drop_ratio": drop_ratio,
        "vol_ratio": vol_ratio,
        "desprop": desprop,
    }


def indicators(df_a, df_b, drop_atr, tick_mult, beta_desprop, atr_n, hold_max):
    s = _base_series(df_a, df_b, atr_n)

    entry_raw = (
        (s["drop_body"] > drop_atr * s["atr_g"])
        & (s["volume_g"] > tick_mult * s["vol_ma_g"])
        & (s["ret_g"] < beta_desprop * s["ret_a"])
    ).fillna(False)

    out = pd.DataFrame(index=df_a.index)
    out["ret_g"] = s["ret_g"]
    out["ret_a"] = s["ret_a"]
    out["atr_g"] = s["atr_g"]
    out["vol_ma_g"] = s["vol_ma_g"]
    out["drop_body"] = s["drop_body"]
    out["drop_ratio"] = s["drop_ratio"]
    out["vol_ratio"] = s["vol_ratio"]
    out["desprop"] = s["desprop"]
    out["desprop_umbral"] = beta_desprop * s["ret_a"]
    out["entry_raw"] = entry_raw.astype(int)
    return out


def generate_signals(df_a, df_b, drop_atr, tick_mult, beta_desprop, atr_n, hold_max):
    s = _base_series(df_a, df_b, atr_n)

    entry_raw = (
        (s["drop_body"] > drop_atr * s["atr_g"])
        & (s["volume_g"] > tick_mult * s["vol_ma_g"])
        & (s["ret_g"] < beta_desprop * s["ret_a"])
    ).fillna(False)

    idx = df_a.index
    n = len(idx)

    open_g = s["open_g"]
    close_g = s["close_g"]
    low_g = s["low_g"]
    atr_g = s["atr_g"]

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    in_pos = False
    entry_open = None
    entry_low = None
    entry_atr = None
    bars_held = 0

    entry_raw_vals = entry_raw.values
    open_vals = open_g.values
    close_vals = close_g.values
    low_vals = low_g.values
    atr_vals = atr_g.values

    for i in range(n):
        if not in_pos:
            if entry_raw_vals[i]:
                entradas_largo.iloc[i] = True
                in_pos = True
                entry_open = open_vals[i]
                entry_low = low_vals[i]
                entry_atr = atr_vals[i]
                bars_held = 0
        else:
            bars_held += 1
            c = close_vals[i]

            cond_target = c > entry_open
            cond_invalida = c < (entry_low - 0.5 * entry_atr)
            cond_tiempo = bars_held >= hold_max

            if cond_target or cond_invalida or cond_tiempo:
                salidas_largo.iloc[i] = True
                in_pos = False
                entry_open = None
                entry_low = None
                entry_atr = None
                bars_held = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto