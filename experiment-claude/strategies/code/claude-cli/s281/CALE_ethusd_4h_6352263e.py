import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 20, "int"),      # hora UTC objetivo de entrada (se redondea al múltiplo de 4h más cercano)
    "umbral_caida": (0.01, 0.15, "float"),  # caída máxima tolerada en el lookback para no comprar en cascada
    "lookback_bars": (3, 10, "int"),     # nº de barras de 4h usadas para medir la caída previa
    "hold_bars": (6, 18, "int"),         # nº de barras de 4h que se mantiene la posición (cubre el fin de semana)
    "stop_pct": (0.02, 0.15, "float"),   # stop de pérdida acumulada desde la entrada
}


def _target_hour(hora_entrada):
    # redondea al múltiplo de 4h más cercano dentro de [0, 20]
    h = int(round(hora_entrada / 4.0)) * 4
    if h > 20:
        h = 20
    if h < 0:
        h = 0
    return h


def indicators(df, hora_entrada, umbral_caida, lookback_bars, hold_bars, stop_pct):
    close = df["close"]

    target_hour = _target_hour(hora_entrada)

    dayofweek = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    is_saturday = (dayofweek == 5).astype(float)
    is_target_hour = (hour == target_hour).astype(float)

    # retorno acumulado de las últimas lookback_bars barras (sin usar datos futuros)
    lookback_return = close.pct_change(periods=lookback_bars)

    no_cascada = (lookback_return > -umbral_caida).astype(float)

    out = pd.DataFrame(index=df.index)
    out["dayofweek"] = dayofweek.astype(float)
    out["hour"] = hour.astype(float)
    out["is_saturday"] = is_saturday
    out["is_target_hour"] = is_target_hour
    out["lookback_return"] = lookback_return
    out["no_cascada"] = no_cascada
    out["entry_condition"] = is_saturday * is_target_hour * no_cascada

    return out


def generate_signals(df, hora_entrada, umbral_caida, lookback_bars, hold_bars, stop_pct):
    close = df["close"]
    n = len(df)

    ind = indicators(df, hora_entrada, umbral_caida, lookback_bars, hold_bars, stop_pct)

    raw_entry = (
        (ind["is_saturday"] > 0.5)
        & (ind["is_target_hour"] > 0.5)
        & (ind["no_cascada"] > 0.5)
        & ind["lookback_return"].notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = None
    bars_in_trade = 0

    close_vals = close.values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            cum_return = (close_vals[i] / entry_price) - 1.0

            hit_stop = cum_return < -stop_pct
            hit_hold = bars_in_trade >= hold_bars

            if hit_stop or hit_hold:
                exits.iloc[i] = True
                in_position = False
                entry_price = None
                bars_in_trade = 0

    return entries, exits