import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_vol": (1.5, 5.0, "float"),
    "umbral_ret": (0.2, 1.2, "float"),
    "ventana_vol": (10, 60, "int"),
    "objetivo_atr": (0.3, 2.0, "float"),
    "max_barras": (5, 60, "int"),
}


def indicators(df, umbral_vol, umbral_ret, ventana_vol, objetivo_atr, max_barras):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Retorno de la propia barra (close vs close anterior), sin datos futuros.
    retorno = close.pct_change()

    # Actividad: volumen de tics relativo a su mediana móvil pasada.
    vol_mediana = volume.rolling(ventana_vol, min_periods=ventana_vol).median()
    vol_ratio = volume / vol_mediana

    # Desplazamiento neto: retorno absoluto relativo a su volatilidad reciente.
    ret_std = retorno.rolling(ventana_vol, min_periods=ventana_vol).std()
    ret_ratio = retorno.abs() / ret_std

    # ATR (rolling, trailing) para calibrar el objetivo de recuperación de precio.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(ventana_vol, min_periods=ventana_vol).mean()

    out = pd.DataFrame(index=df.index)
    out["retorno"] = retorno
    out["vol_mediana"] = vol_mediana
    out["vol_ratio"] = vol_ratio
    out["ret_std"] = ret_std
    out["ret_ratio"] = ret_ratio
    out["tr"] = tr
    out["atr"] = atr
    out["cuerpo_bajista"] = (close < open_).astype(float)
    return out


def generate_signals(df, umbral_vol, umbral_ret, ventana_vol, objetivo_atr, max_barras):
    ind = indicators(df, umbral_vol, umbral_ret, ventana_vol, objetivo_atr, max_barras)

    open_ = df["open"]
    close = df["close"]
    volume = df["volume"]

    # Condición sobre la barra ya cerrada: mucha actividad, poco desplazamiento neto,
    # y ese poco desplazamiento fue hacia abajo (el lado que pagó por salir).
    condicion = (
        (volume > umbral_vol * ind["vol_mediana"])
        & (ind["retorno"].abs() < umbral_ret * ind["ret_std"])
        & (close < open_)
    )
    condicion = condicion.fillna(False)

    # Se entra en la barra siguiente a la señal (no en la misma barra que la genera).
    entradas_raw = condicion.shift(1).fillna(False)
    # ATR conocido en el momento de la señal (misma barra que generó la condición),
    # desplazado para quedar alineado con la barra de entrada: no usa datos futuros.
    atr_senal = ind["atr"].shift(1)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entradas_arr = entradas_raw.to_numpy()
    atr_senal_arr = atr_senal.to_numpy()
    open_arr = open_.to_numpy()
    close_arr = close.to_numpy()

    en_posicion = False
    precio_entrada = 0.0
    precio_objetivo = 0.0
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            alcanzo_objetivo = close_arr[i] >= precio_objetivo
            alcanzo_limite_tiempo = barras_en_posicion >= max_barras
            if alcanzo_objetivo or alcanzo_limite_tiempo:
                exits[i] = True
                en_posicion = False
        else:
            atr_val = atr_senal_arr[i]
            if entradas_arr[i] and not np.isnan(atr_val):
                entries[i] = True
                en_posicion = True
                precio_entrada = open_arr[i]
                precio_objetivo = precio_entrada + objetivo_atr * atr_val
                barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits