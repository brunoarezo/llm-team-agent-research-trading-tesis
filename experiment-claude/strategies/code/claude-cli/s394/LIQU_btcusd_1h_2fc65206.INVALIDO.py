import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_act": (12, 240, "int"),
    "umbral_sigma": (1.5, 4.0, "float"),
    "umbral_delgadez": (0.5, 1.3, "float"),
    "hold_max": (2, 24, "int"),
}


def indicators(df, ventana_act, umbral_sigma, umbral_delgadez, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    r = close.pct_change()

    # Actividad relativa: volumen actual vs. media de volumen de las
    # `ventana_act` barras PREVIAS (excluye la barra actual -> shift(1)).
    vol_media_prev = volume.shift(1).rolling(ventana_act, min_periods=ventana_act).mean()
    a = volume / vol_media_prev

    # Desviación típica del retorno sobre las `ventana_act` barras previas
    # (excluye el retorno de la barra actual -> shift(1)).
    r_std_prev = r.shift(1).rolling(ventana_act, min_periods=ventana_act).std()
    c = r / r_std_prev

    rango = (high - low).replace(0, np.nan)
    pos_cierre = (close - low) / rango

    out = pd.DataFrame(index=df.index)
    out["retorno"] = r
    out["actividad_rel"] = a
    out["caida_normalizada"] = c
    out["pos_cierre_barra"] = pos_cierre
    return out


def generate_signals(df, ventana_act, umbral_sigma, umbral_delgadez, hold_max):
    ind = indicators(df, ventana_act, umbral_sigma, umbral_delgadez, hold_max)
    close = df["close"]

    cond_desplome = ind["caida_normalizada"] < -umbral_sigma
    cond_delgado = ind["actividad_rel"] < umbral_delgadez
    cond_sin_recup = ind["pos_cierre_barra"] < 0.4

    señal_entrada = (cond_desplome & cond_delgado & cond_sin_recup).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    señal_vals = señal_entrada.values

    en_posicion = False
    barra_entrada = -1
    close_objetivo = np.nan  # close de la barra anterior a la barra de desplome

    for i in range(n):
        if not en_posicion:
            if señal_vals[i]:
                # close previo a la barra de desplome = close[i-1]
                if i - 1 >= 0:
                    entries[i] = True
                    en_posicion = True
                    barra_entrada = i
                    close_objetivo = close_vals[i - 1]
        else:
            barras_transcurridas = i - barra_entrada
            recuperado = close_vals[i] > close_objetivo
            tope_tiempo = barras_transcurridas >= hold_max
            if recuperado or tope_tiempo:
                exits[i] = True
                en_posicion = False
                barra_entrada = -1
                close_objetivo = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits