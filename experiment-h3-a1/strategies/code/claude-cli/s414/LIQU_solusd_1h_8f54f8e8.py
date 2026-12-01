import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (30, 250, "int"),
    "pct_volumen": (0.80, 0.97, "float"),
    "umbral_caida": (1.0, 3.5, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, ventana, pct_volumen, umbral_caida, hold_max):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()

    # Percentil rolling del volumen de tics (relativo a su propia ventana)
    vol_rank = volume.rolling(ventana, min_periods=ventana).rank(pct=True)

    # Desviacion tipica de retornos de la misma ventana (solo datos pasados)
    ret_std = ret.rolling(ventana, min_periods=ventana).std()

    caida_normalizada = ret / ret_std

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_rank"] = vol_rank
    out["ret_std"] = ret_std
    out["caida_normalizada"] = caida_normalizada
    return out


def generate_signals(df, ventana, pct_volumen, umbral_caida, hold_max):
    close = df["close"]
    ind = indicators(df, ventana, pct_volumen, umbral_caida, hold_max)

    vol_rank = ind["vol_rank"]
    caida_normalizada = ind["caida_normalizada"]

    condicion_disparo = (vol_rank > pct_volumen) & (caida_normalizada < -umbral_caida)
    condicion_disparo = condicion_disparo.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    disparo_vals = condicion_disparo.to_numpy()

    en_posicion = False
    barra_entrada = -1
    nivel_recuperacion = np.nan

    for i in range(n):
        if en_posicion:
            barras_transcurridas = i - barra_entrada
            if close_vals[i] > nivel_recuperacion or barras_transcurridas >= hold_max:
                exits[i] = True
                en_posicion = False

        # Disparo detectado en la barra anterior (ya cerrada) -> entrar en esta barra
        if not en_posicion and i > 0 and disparo_vals[i - 1]:
            # Nivel previo a la caida: cierre de la barra anterior a la que cayo
            if i - 2 >= 0:
                nivel_recuperacion = close_vals[i - 2]
            else:
                nivel_recuperacion = close_vals[i - 1]
            entries[i] = True
            en_posicion = True
            barra_entrada = i

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)

    return entries, exits