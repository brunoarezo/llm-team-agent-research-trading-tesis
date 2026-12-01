import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),        # periodo para el ATR (volatilidad de referencia)
    "k": (0.3, 2.5, "float"),       # umbral de caida en multiplos de ATR/close
    "vol_n": (5, 30, "int"),        # periodo de la media movil de volumen
    "vol_mult": (1.0, 3.0, "float"),# multiplicador de volumen para considerar actividad excepcional
    "hold_max": (2, 10, "int"),     # barras maximas en posicion antes de salida forzada
}


def indicators(df, atr_n, k, vol_n, vol_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # Retorno de la barra cerrada respecto a la anterior
    r = close / prev_close - 1.0

    # ATR clasico (rolling mean de True Range), usando solo datos ya cerrados
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    # Media movil de volumen de las vol_n barras PREVIAS (excluye la barra actual
    # para no comparar el volumen de la barra contra si mismo)
    vol_ma = volume.rolling(window=vol_n, min_periods=vol_n).mean().shift(1)

    # Posicion del cierre dentro del rango de la propia barra (0=low, 1=high)
    bar_range = (high - low).replace(0.0, np.nan)
    range_pos = (close - low) / bar_range
    range_pos = range_pos.fillna(0.5)  # barra sin rango -> posicion neutra

    out = pd.DataFrame(
        {
            "r": r,
            "atr": atr,
            "vol_ma": vol_ma,
            "volume": volume,
            "range_pos": range_pos,
            "drop_threshold": -k * (atr / close),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, k, vol_n, vol_mult, hold_max):
    ind = indicators(df, atr_n, k, vol_n, vol_mult, hold_max)

    r = ind["r"]
    drop_threshold = ind["drop_threshold"]
    vol_ma = ind["vol_ma"]
    range_pos = ind["range_pos"]
    volume = df["volume"]
    close = df["close"]
    high = df["high"]

    cond = (
        (r < drop_threshold)
        & (volume > vol_mult * vol_ma)
        & (range_pos < (1.0 / 3.0))
    ).fillna(False)

    # Marca la ultima barra de cada sesion (dia) para forzar el cierre intradia
    day = pd.Series(df.index.date, index=df.index)
    is_last_of_day = day != day.shift(-1)
    is_last_of_day = is_last_of_day.fillna(True)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_high = None
    bars_since_entry = 0

    cond_vals = cond.values
    close_vals = close.values
    high_vals = high.values
    last_day_vals = is_last_of_day.values

    for i in range(n):
        exited_this_bar = False

        if in_position:
            bars_since_entry += 1
            if close_vals[i] > entry_high:
                exits.iloc[i] = True
                in_position = False
                exited_this_bar = True
            elif bars_since_entry >= hold_max:
                exits.iloc[i] = True
                in_position = False
                exited_this_bar = True
            elif last_day_vals[i]:
                exits.iloc[i] = True
                in_position = False
                exited_this_bar = True

        if not in_position and not exited_this_bar and not last_day_vals[i]:
            if cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_high = high_vals[i]
                bars_since_entry = 0

    return entries, exits