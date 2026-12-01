import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_asia": (0, 23, "int"),     # hora (según el índice del df) que marca el arranque de la sesión Sídney-Tokio
    "k_vol": (0.2, 2.5, "float"),    # múltiplo de ATR que debe superar el movimiento de la barra asiática
    "n_atr": (5, 30, "int"),         # periodo del ATR usado como referencia de volatilidad
    "n_us_bars": (2, 8, "int"),      # nº de barras previas de la sesión americana usadas para el retorno acumulado
    "hold_bars": (2, 24, "int"),     # nº máximo de barras que se mantiene la posición si no revierte antes
}


def indicators(df, hora_asia, k_vol, n_atr, n_us_bars, hold_bars):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)

    # --- Volatilidad (ATR clásico, solo con datos hasta la barra actual, ya cerrada) ---
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()

    # --- Movimiento propio de la barra asiática candidata ---
    bar_return = close - open_

    # --- Retorno acumulado de las n_us_bars barras americanas previas a la barra actual ---
    # (todas anteriores a la barra en curso, sin usar información futura)
    us_cum_ret = close.shift(1) - close.shift(1 + n_us_bars)

    # --- Punto medio de la barra y nivel de reversión objetivo (cierre americano previo) ---
    midpoint = (high + low) / 2.0
    target_level = close.shift(1)

    # --- Marca de hora de la barra de arranque asiático ---
    is_asia_hour = (df.index.hour == hora_asia).astype(float)

    # --- Condición cruda de entrada (sin todavía el control de posición abierta) ---
    entry_cond = (
        (is_asia_hour > 0)
        & atr.notna()
        & (bar_return <= -k_vol * atr)
        & us_cum_ret.notna()
        & (us_cum_ret > 0)
        & (close < midpoint)
    )

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_return": bar_return,
            "us_cum_ret": us_cum_ret,
            "midpoint": midpoint,
            "target_level": target_level,
            "is_asia_hour": is_asia_hour,
            "entry_cond": entry_cond.astype(float),
            "hold_bars_param": float(hold_bars),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_asia, k_vol, n_atr, n_us_bars, hold_bars):
    ind = indicators(df, hora_asia, k_vol, n_atr, n_us_bars, hold_bars)

    entry_cond = ind["entry_cond"].values.astype(bool)
    target_arr = ind["target_level"].values
    closes = df["close"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0
    current_target = np.nan

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            recovered = (not math.isnan(current_target)) and (closes[i] >= current_target)
            timed_out = bars_in_trade >= hold_bars
            if recovered or timed_out:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                current_target = np.nan
        else:
            if entry_cond[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
                current_target = target_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits