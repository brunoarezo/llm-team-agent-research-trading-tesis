import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "r_min": (0.0015, 0.0045, "float"),   # umbral de caida americana |r_us| minimo para disparar la entrada (0.30% ~ centro)
    "ma_period": (100, 300, "int"),       # periodo de la media movil de tendencia (filtro anti-desplome)
    "target_frac": (0.25, 0.75, "float"), # fraccion de |r_us| usada como objetivo de recuperacion intradia
    "atr_mult": (0.3, 1.7, "float"),      # multiplo de ATR que define la distancia del stop desde la entrada
    "atr_period": (10, 40, "int"),        # periodo del ATR usado para calcular el stop
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, r_min, ma_period, target_frac, atr_mult, atr_period):
    # Se asume que el indice viene en UTC, como en la definicion de la idea.
    hour = df.index.hour

    close = df["close"]

    # Rendimiento de la ventana americana (14:00 a 21:00 UTC -> barras 14..20).
    # Se propaga hacia adelante de forma causal: el valor solo queda "fijado"
    # una vez que ya se observo el cierre de la barra de las 20:00.
    us_open = close.where(hour == 14).ffill()
    us_close = close.where(hour == 20).ffill()
    r_us = (us_close - us_open) / us_open
    # Antes de que exista un primer cierre americano observado, r_us queda NaN.
    r_us = r_us.where(us_close.notna() & us_open.notna())

    ma = close.rolling(ma_period, min_periods=ma_period).mean()

    tr = _true_range(df)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["r_us"] = r_us
    out["ma"] = ma
    out["atr"] = atr
    out["above_ma"] = close > ma
    return out


def generate_signals(df, r_min, ma_period, target_frac, atr_mult, atr_period):
    ind = indicators(df, r_min, ma_period, target_frac, atr_mult, atr_period)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    hour = ind["hour"].to_numpy()
    r_us = ind["r_us"].to_numpy()
    above_ma = ind["above_ma"].to_numpy()
    atr = ind["atr"].to_numpy()

    max_hold = 7  # barras de la ventana asiatica (00:00 a 07:00 UTC)

    in_position = False
    target_price = np.nan
    stop_price = np.nan
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            # Solo se evalua la entrada en la primera barra de la sesion asiatica.
            if hour[i] == 0 and not np.isnan(r_us[i]) and not np.isnan(atr[i]) and above_ma[i]:
                if r_us[i] < -r_min:
                    entries.iat[i] = True
                    in_position = True
                    entry_price = close[i]
                    # atr_mult y atr_period fijan directamente el nivel de stop.
                    stop_price = entry_price - atr_mult * atr[i]
                    # target_frac fija directamente el nivel de objetivo de recuperacion.
                    target_price = entry_price * (1.0 + target_frac * abs(r_us[i]))
                    bars_in_trade = 0
        else:
            bars_in_trade += 1
            hit_target = close[i] >= target_price
            hit_stop = close[i] <= stop_price
            time_out = bars_in_trade >= max_hold
            if hit_target or hit_stop or time_out:
                exits.iat[i] = True
                in_position = False

    return entries, exits