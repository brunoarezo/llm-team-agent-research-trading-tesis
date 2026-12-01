import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (8, 30, "int"),
    "f": (0.1, 0.5, "float"),
    "hold": (2, 6, "int"),
}


def indicators(df, k, f, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Suelo de cierres: minimo de los k cierres anteriores, sin incluir la barra actual
    suelo_cierres = close.shift(1).rolling(window=k, min_periods=k).min()

    # Posicion relativa del cierre dentro del rango de la barra actual
    rango = (high - low).replace(0.0, np.nan)
    pos_en_barra = (close - low) / rango

    # Nivel de referencia para la posicion minima aceptada dentro de la barra
    nivel_f = low + f * (high - low)

    out = pd.DataFrame(index=df.index)
    out["suelo_cierres"] = suelo_cierres
    out["pos_en_barra"] = pos_en_barra
    out["nivel_f"] = nivel_f
    out["close"] = close
    return out


def generate_signals(df, k, f, hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, k, f, hold)
    suelo_cierres = ind["suelo_cierres"]
    nivel_f = ind["nivel_f"]

    # Hora de broker: se asume disponible en el indice (hora del timestamp)
    hora = pd.Series(df.index.hour, index=df.index)

    condicion_nuevo_suelo = close < suelo_cierres
    condicion_absorcion = close >= nivel_f
    condicion_hora = hora != 0

    entrada_cruda = (
        condicion_nuevo_suelo
        & condicion_absorcion
        & condicion_hora
        & suelo_cierres.notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barra_entrada = -1
    nivel_salida = np.nan

    idx = df.index

    i = 0
    while i < n:
        if not en_posicion:
            if entrada_cruda.iloc[i]:
                entries.iloc[i] = True
                en_posicion = True
                barra_entrada = i
                nivel_salida = suelo_cierres.iloc[i]
        else:
            barras_transcurridas = i - barra_entrada
            condicion_tiempo = barras_transcurridas >= hold
            condicion_reversion = close.iloc[i] >= nivel_salida

            if condicion_tiempo or condicion_reversion:
                salida_idx = i
                # Si la barra de salida tiene hora 00, desplazar a la siguiente (hora 04)
                if salida_idx < n and hora.iloc[salida_idx] == 0 and salida_idx + 1 < n:
                    salida_idx = salida_idx + 1

                if salida_idx < n:
                    exits.iloc[salida_idx] = True
                    en_posicion = False
                    barra_entrada = -1
                    nivel_salida = np.nan
                    i = salida_idx
                else:
                    # No hay barra siguiente disponible; se cierra en la ultima barra
                    exits.iloc[i] = True
                    en_posicion = False
                    barra_entrada = -1
                    nivel_salida = np.nan
        i += 1

    return entries, exits