import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drop_sigma": (1.0, 4.0, "float"),
    "vol_len": (10, 150, "int"),
    "close_pos": (0.3, 0.9, "float"),
    "ma_len": (5, 60, "int"),
    "hold_max": (3, 72, "int"),
}


def indicators(df, drop_sigma, vol_len, close_pos, ma_len, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno cierre a cierre de la barra actual (conocido al cierre de la barra)
    ret = close.pct_change()

    # Volatilidad de retornos calculada SOLO con barras previas (shift evita usar
    # la barra actual en su propia referencia de volatilidad)
    vol = ret.rolling(vol_len, min_periods=vol_len).std().shift(1)

    # Rango de la barra actual y mediana de rango de barras previas
    rng = high - low
    median_range = rng.rolling(vol_len, min_periods=vol_len).median().shift(1)

    # Posición del cierre dentro del rango de su propia barra ya cerrada
    span = (high - low).replace(0, np.nan)
    close_pos_ratio = (close - low) / span

    # Media móvil corta de cierre para la salida por retorno a la media
    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    out = pd.DataFrame(
        {
            "ret": ret,
            "vol": vol,
            "range": rng,
            "median_range": median_range,
            "close_pos_ratio": close_pos_ratio,
            "ma": ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, drop_sigma, vol_len, close_pos, ma_len, hold_max):
    ind = indicators(df, drop_sigma, vol_len, close_pos, ma_len, hold_max)

    close = df["close"]
    ret = ind["ret"]
    vol = ind["vol"]
    rng = ind["range"]
    median_range = ind["median_range"]
    close_pos_ratio = ind["close_pos_ratio"]
    ma = ind["ma"]

    # (a) caída de varias desviaciones respecto a la volatilidad reciente (previa)
    cond_drop = ret < (-drop_sigma * vol)
    # (b) rechazo materializado: cierre en el tercio (o más) superior del rango propio
    cond_rejection = close_pos_ratio > close_pos
    # (c) desplazamiento real: rango de la barra por encima de la mediana reciente
    cond_range = rng > median_range

    raw_entry = (cond_drop & cond_rejection & cond_range).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    ma_vals = ma.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iat[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            ma_i = ma_vals[i]
            cond_ma_exit = (not math.isnan(ma_i)) and (close_vals[i] > ma_i)
            cond_hold_exit = bars_in_pos >= hold_max
            if cond_ma_exit or cond_hold_exit:
                exits.iat[i] = True
                in_position = False

    return entries, exits