import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_caida": (4, 20, "int"),        # barras de 30min usadas para medir la caída acumulada (2h-10h)
    "vent": (20, 100, "int"),         # ventana para estimar volatilidad/ATR de referencia
    "k_sigma": (1.0, 4.0, "float"),   # umbral de caída normalizada (en desviaciones típicas)
    "hold_max": (4, 96, "int"),       # barras máximas en posición (2h-48h)
    "k_stop": (1.0, 5.0, "float"),    # múltiplo de ATR para el stop
}


def indicators(df, n_caida, vent, k_sigma, hold_max, k_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Retorno logarítmico barra a barra (causal)
    log_ret = np.log(close / close.shift(1))

    # Caída acumulada normalizada de las últimas n_caida barras (causal, cierra en la barra actual)
    cum_ret_n = log_ret.rolling(n_caida, min_periods=n_caida).sum()

    # Desviación típica de esa métrica medida sobre las últimas vent barras (causal)
    cum_ret_std = cum_ret_n.rolling(vent, min_periods=vent).std()

    # Umbral de caída (nivel, negativo)
    umbral_caida = -k_sigma * cum_ret_std

    # True range y ATR causal
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(vent, min_periods=vent).mean()

    # Agotamiento del flujo: volumen de la barra actual vs la anterior
    vol_actual = volume
    vol_prev = volume.shift(1)

    # Posición del cierre dentro del rango de la barra actual (recuperación intrabarra)
    bar_range = (high - low).replace(0.0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    # Marca de calendario: sábado(5), domingo(6), o lunes(0) antes de las 08:00 UTC
    dow = df.index.dayofweek
    hour = df.index.hour
    es_finde_liquidez_baja = pd.Series(
        (dow == 5) | (dow == 6) | ((dow == 0) & (hour < 8)),
        index=df.index,
    )

    # Marca de reapertura de liquidez normal (lunes desde las 12:00 UTC)
    es_reapertura_lunes = pd.Series(
        (dow == 0) & (hour >= 12),
        index=df.index,
    )

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "cum_ret_n": cum_ret_n,
            "cum_ret_std": cum_ret_std,
            "umbral_caida": umbral_caida,
            "atr": atr,
            "vol_actual": vol_actual,
            "vol_prev": vol_prev,
            "close_pos_in_range": close_pos_in_range,
            "close_ref_n_atras": close.shift(n_caida),
            "es_finde_liquidez_baja": es_finde_liquidez_baja.astype(float),
            "es_reapertura_lunes": es_reapertura_lunes.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_caida, vent, k_sigma, hold_max, k_stop):
    ind = indicators(df, n_caida, vent, k_sigma, hold_max, k_stop)
    close = df["close"]

    cond_calendario = ind["es_finde_liquidez_baja"] > 0.5
    cond_caida = ind["cum_ret_n"] < ind["umbral_caida"]
    cond_agotamiento_volumen = ind["vol_actual"] < ind["vol_prev"]
    cond_recuperacion_intrabarra = ind["close_pos_in_range"] >= 0.5

    señal_entrada_cruda = (
        cond_calendario
        & cond_caida
        & cond_agotamiento_volumen
        & cond_recuperacion_intrabarra
    ).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    ref_close_vals = ind["close_ref_n_atras"].values
    atr_vals = ind["atr"].values
    señal_vals = señal_entrada_cruda.values
    reopen_vals = (ind["es_reapertura_lunes"] > 0.5).values

    en_posicion = False
    barras_en_pos = 0
    nivel_recuperacion = np.nan
    precio_entrada = np.nan
    stop_nivel = np.nan

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            precio_actual = close_vals[i]

            salida_recuperacion = (not np.isnan(nivel_recuperacion)) and (
                precio_actual >= nivel_recuperacion
            )
            salida_tiempo = barras_en_pos >= hold_max
            salida_forzada_lunes = reopen_vals[i]
            salida_stop = (not np.isnan(stop_nivel)) and (precio_actual <= stop_nivel)

            if salida_recuperacion or salida_tiempo or salida_forzada_lunes or salida_stop:
                exits[i] = True
                en_posicion = False
                barras_en_pos = 0
                nivel_recuperacion = np.nan
                precio_entrada = np.nan
                stop_nivel = np.nan
            continue

        if señal_vals[i] and not np.isnan(ref_close_vals[i]) and not np.isnan(atr_vals[i]):
            entries[i] = True
            en_posicion = True
            barras_en_pos = 0
            nivel_recuperacion = ref_close_vals[i]
            precio_entrada = close_vals[i]
            stop_nivel = precio_entrada - k_stop * atr_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits