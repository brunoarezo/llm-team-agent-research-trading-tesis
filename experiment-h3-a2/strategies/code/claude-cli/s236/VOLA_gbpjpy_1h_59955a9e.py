import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "pct_comp": (0.10, 0.50, "float"),
    "donchian_n": (10, 60, "int"),
    "exit_n": (5, 40, "int"),
    "hold_max": (5, 60, "int"),
}

# Ventana larga fija para el percentil de compresión (no es libre: define la
# escala de "largo plazo" frente a la cual se mide la compresión relativa).
_VENT_PCT = 300
# Ventana de apertura de Londres en UTC (fija, forma parte de la tesis).
_HORA_INI = 7
_HORA_FIN = 10


def _percentil_rango(x):
    ultimo = x[-1]
    return np.mean(x <= ultimo)


def indicators(df, atr_n, pct_comp, donchian_n, exit_n, hold_max):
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

    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    atr_percentil = atr.rolling(_VENT_PCT, min_periods=_VENT_PCT).apply(
        _percentil_rango, raw=True
    )

    compresion = (atr_percentil <= pct_comp).fillna(False)

    donchian_high_prev = (
        high.shift(1).rolling(donchian_n, min_periods=donchian_n).max()
    )

    horas = pd.Series(df.index.hour, index=df.index)
    en_sesion = (horas >= _HORA_INI) & (horas <= _HORA_FIN)

    ruptura = (
        compresion
        & en_sesion
        & (close > donchian_high_prev)
    ).fillna(False)

    exit_low_prev = low.shift(1).rolling(exit_n, min_periods=exit_n).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_percentil"] = atr_percentil
    out["compresion"] = compresion.astype(float)
    out["donchian_high_prev"] = donchian_high_prev
    out["en_sesion"] = en_sesion.astype(float)
    out["ruptura"] = ruptura.astype(float)
    out["exit_low_prev"] = exit_low_prev
    out["hold_max"] = float(hold_max)
    return out


def generate_signals(df, atr_n, pct_comp, donchian_n, exit_n, hold_max):
    ind = indicators(df, atr_n, pct_comp, donchian_n, exit_n, hold_max)
    close = df["close"]
    ruptura = ind["ruptura"].astype(bool)
    exit_low_prev = ind["exit_low_prev"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0
    ruptura_prev = False
    close_prev = np.nan

    close_vals = close.to_numpy()
    ruptura_vals = ruptura.to_numpy()
    exit_low_vals = exit_low_prev.to_numpy()

    for i in range(n):
        c = close_vals[i]

        if en_posicion:
            barras_en_pos += 1
            umbral_salida = exit_low_vals[i]
            salida_canal = (not np.isnan(umbral_salida)) and (c < umbral_salida)
            salida_tiempo = barras_en_pos >= hold_max
            if salida_canal or salida_tiempo:
                exits.iat[i] = True
                en_posicion = False
                barras_en_pos = 0
        else:
            if ruptura_prev and (not np.isnan(close_prev)) and (c > close_prev):
                entries.iat[i] = True
                en_posicion = True
                barras_en_pos = 0

        ruptura_prev = bool(ruptura_vals[i])
        close_prev = c

    return entries, exits