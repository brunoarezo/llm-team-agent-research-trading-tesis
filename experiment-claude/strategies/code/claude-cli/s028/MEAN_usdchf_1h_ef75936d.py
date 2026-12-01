import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_entrada": (0.8, 2.5, "float"),
    "vol_lookback": (50, 150, "int"),
    "n_barras_salida": (3, 12, "int"),
    "pct_recuperacion": (0.4, 0.8, "float"),
    "k_stop": (1.2, 3.0, "float"),
}


def _is_fixing_hour(index):
    # Barra horaria que cubre 15:00-16:00 GMT: se identifica por la hora
    # de apertura de la barra (hour == 15).
    return index.hour == 15


def indicators(df, k_entrada, vol_lookback, n_barras_salida, pct_recuperacion, k_stop):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    ret_barra = close / open_ - 1.0

    # Retornos horarios pasados (para sigma), sin usar la barra actual
    ret_horario = close.pct_change()
    sigma = ret_horario.rolling(vol_lookback, min_periods=vol_lookback).std().shift(1)

    # Mediana de volumen de las últimas vol_lookback barras, sin incluir la actual
    vol_mediana = volume.rolling(vol_lookback, min_periods=vol_lookback).median().shift(1)

    es_fixing = pd.Series(_is_fixing_hour(df.index), index=df.index)

    z_score = ret_barra / sigma.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ret_barra"] = ret_barra
    out["sigma"] = sigma
    out["vol_mediana"] = vol_mediana
    out["es_fixing"] = es_fixing.astype(float)
    out["z_score"] = z_score
    out["umbral_entrada"] = -k_entrada * sigma
    out["stop_nivel"] = close - k_stop * sigma * close
    return out


def generate_signals(df, k_entrada, vol_lookback, n_barras_salida, pct_recuperacion, k_stop):
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]
    n = len(df)

    ind = indicators(df, k_entrada, vol_lookback, n_barras_salida, pct_recuperacion, k_stop)
    ret_barra = ind["ret_barra"]
    sigma = ind["sigma"]
    vol_mediana = ind["vol_mediana"]
    es_fixing = ind["es_fixing"].astype(bool)

    cond_sobreextension = ret_barra < (-k_entrada * sigma)
    cond_volumen = volume > vol_mediana
    cond_datos_validos = sigma.notna() & vol_mediana.notna()

    entrada_candidata = es_fixing & cond_sobreextension & cond_volumen & cond_datos_validos

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barra_entrada = -1
    precio_entrada = np.nan
    stop_nivel = np.nan
    desplazamiento_entrada = np.nan  # magnitud (positiva) del movimiento adverso en la barra de entrada
    objetivo_recuperacion = np.nan

    close_vals = close.values
    high_vals = df["high"].values
    low_vals = df["low"].values
    entrada_arr = entrada_candidata.values

    for i in range(n):
        if not en_posicion:
            if entrada_arr[i]:
                en_posicion = True
                barra_entrada = i
                precio_entrada = close_vals[i]
                stop_nivel = precio_entrada - k_stop * sigma.iloc[i] * precio_entrada
                # desplazamiento de la barra de entrada = caída desde open a close
                desplazamiento_entrada = open_.iloc[i] - close_vals[i]
                objetivo_recuperacion = precio_entrada + pct_recuperacion * desplazamiento_entrada
                entries.iloc[i] = True
        else:
            barras_transcurridas = i - barra_entrada
            salir = False

            # Stop de protección (usando el low de la barra actual)
            if low_vals[i] <= stop_nivel:
                salir = True

            # Recuperación del 60% del desplazamiento
            if not salir and high_vals[i] >= objetivo_recuperacion:
                salir = True

            # Salida por tiempo
            if not salir and barras_transcurridas >= n_barras_salida:
                salir = True

            if salir:
                exits.iloc[i] = True
                en_posicion = False
                barra_entrada = -1
                precio_entrada = np.nan
                stop_nivel = np.nan
                desplazamiento_entrada = np.nan
                objetivo_recuperacion = np.nan

    return entries, exits