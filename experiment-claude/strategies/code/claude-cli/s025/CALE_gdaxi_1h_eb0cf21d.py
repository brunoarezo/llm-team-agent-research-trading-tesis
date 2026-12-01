import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (11, 17, "int"),   # hora del día (bar de apertura) para entrar el viernes por la tarde
    "hora_salida": (14, 20, "int"),    # hora del día del cierre de la última barra de la sesión del viernes
    "lookback_min": (5, 20, "int"),    # nº de barras de 1h para el filtro de mínimo del jueves
    "atr_period": (5, 30, "int"),      # periodo del ATR usado para el stop
    "atr_mult": (0.5, 2.5, "float"),   # múltiplo de ATR para el stop de pérdida
}


def indicators(df, hora_entrada, hora_salida, lookback_min, atr_period, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # mínimo de las últimas `lookback_min` barras, excluyendo la barra actual (shift(1))
    roll_min_low = low.rolling(lookback_min, min_periods=lookback_min).min().shift(1)

    dow = df.index.dayofweek
    hour = df.index.hour

    thursday_mask = dow == 3
    close_ge_min = (close >= roll_min_low).astype(float)
    thursday_ok_raw = pd.Series(
        np.where(thursday_mask, close_ge_min, np.nan), index=df.index
    )
    # propaga hacia delante (solo pasado -> presente) la última condición conocida del jueves
    thursday_ok = thursday_ok_raw.ffill()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["roll_min_low"] = roll_min_low
    out["thursday_ok"] = thursday_ok
    out["is_friday"] = (dow == 4).astype(float)
    out["hour"] = hour.astype(float)
    return out


def generate_signals(df, hora_entrada, hora_salida, lookback_min, atr_period, atr_mult):
    ind = indicators(df, hora_entrada, hora_salida, lookback_min, atr_period, atr_mult)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    dow = df.index.dayofweek
    hour = df.index.hour
    close = df["close"].values
    low = df["low"].values
    atr_vals = ind["atr"].values
    thursday_ok_vals = ind["thursday_ok"].values

    in_position = False
    stop_price = -np.inf

    for i in range(n):
        if in_position:
            # stop de pérdida intrabarra
            if low[i] <= stop_price:
                exits.iloc[i] = True
                in_position = False
                continue
            # salida programada al cierre de la sesión del viernes
            if dow[i] == 4 and hour[i] == hora_salida:
                exits.iloc[i] = True
                in_position = False
                continue
            # salvaguarda: nunca mantener posición fuera del viernes (sin fin de semana)
            if dow[i] != 4:
                exits.iloc[i] = True
                in_position = False
                continue
        else:
            if dow[i] == 4 and hour[i] == hora_entrada:
                cond = thursday_ok_vals[i]
                atr_i = atr_vals[i]
                if not np.isnan(cond) and cond == 1.0 and not np.isnan(atr_i):
                    entries.iloc[i] = True
                    in_position = True
                    stop_price = close[i] - atr_mult * atr_i

    return entries, exits