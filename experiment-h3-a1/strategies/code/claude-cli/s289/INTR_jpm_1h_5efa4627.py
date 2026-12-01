import pandas as pd
import numpy as np
import math

# Numero fijo de barras de 1h que tiene una sesion regular (9:30-16:00 con
# barras horarias): 10:30,11:30,12:30,13:30,14:30,15:30,16:00 -> 7 barras.
# Es un hecho de calendario conocido de antemano, no un dato derivado del
# futuro de la propia serie de precios/volumen.
N_BARS_PER_DAY = 7

PARAM_SPACE = {
    "umbral_ret": (0.1, 3.0, "float"),   # % minimo de caida intradia acumulada
    "mult_vol": (1.0, 4.0, "float"),     # multiplo de volumen mediano de referencia
    "n_ref": (5, 60, "int"),             # sesiones pasadas para la mediana de volumen
    "stop_atr": (0.5, 5.0, "float"),     # distancia de stop en múltiplos de ATR
    "atr_period": (5, 30, "int"),        # periodo del ATR
}


def _pos_in_day(df):
    # Posicion (0-indexada) de la barra dentro de su sesion, usando solo el
    # orden de llegada de las barras (cumcount): en la barra t solo cuenta
    # cuantas barras de ese mismo dia ya se vieron hasta t inclusive, nunca
    # cuantas habra en total ese dia.
    day_key = df.index.normalize()
    return df.groupby(day_key).cumcount()


def indicators(df, umbral_ret, mult_vol, n_ref, stop_atr, atr_period):
    day_key = df.index.normalize()
    pos = _pos_in_day(df)

    # Apertura de la sesion en curso: el primer valor de "open" del grupo,
    # que por construccion ya ocurrio en o antes de la barra actual.
    day_open = df.groupby(day_key)["open"].transform("first")
    intraday_ret = (df["close"] - day_open) / day_open * 100.0

    # Mediana de volumen de la MISMA posicion horaria (mismo "tramo" del dia)
    # en las n_ref sesiones previas, excluyendo la sesion actual via shift(1)
    # dentro de cada grupo de posicion (grupo ordenado cronologicamente).
    vol_ref_median = df.groupby(pos)["volume"].transform(
        lambda s: s.rolling(n_ref, min_periods=n_ref).median().shift(1)
    )
    vol_ratio = df["volume"] / vol_ref_median

    # ATR causal: usa solo barras pasadas (incluida la actual) via rolling.
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    # Distancia (en ATR) entre la apertura del dia y el cierre actual: sirve
    # para no entrar cuando el retroceso ya es tan grande que un stop
    # stop_atr*ATR se hubiera activado antes de poder tomar la posicion.
    drawdown_atr = (day_open - df["close"]) / atr

    # Posicion dentro del dia, fija por calendario y por tanto causal.
    is_penultimate_bar = (pos == (N_BARS_PER_DAY - 2)).astype(float)
    is_last_bar = (pos == (N_BARS_PER_DAY - 1)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["intraday_ret_pct"] = intraday_ret
    out["vol_ratio"] = vol_ratio
    out["atr"] = atr
    out["drawdown_atr"] = drawdown_atr
    out["pos_in_day"] = pos.astype(float)
    out["is_penultimate_bar"] = is_penultimate_bar
    out["is_last_bar"] = is_last_bar
    return out


def generate_signals(df, umbral_ret, mult_vol, n_ref, stop_atr, atr_period):
    ind = indicators(df, umbral_ret, mult_vol, n_ref, stop_atr, atr_period)

    is_penultimate_bar = ind["is_penultimate_bar"] == 1.0
    is_last_bar = ind["is_last_bar"] == 1.0

    weak_session = ind["intraday_ret_pct"] < -umbral_ret
    vol_spike = ind["vol_ratio"] > mult_vol
    room_before_stop = ind["drawdown_atr"] < stop_atr

    entries = (
        is_penultimate_bar
        & weak_session
        & vol_spike
        & room_before_stop
    ).fillna(False)

    exits = is_last_bar.fillna(False)

    return entries, exits