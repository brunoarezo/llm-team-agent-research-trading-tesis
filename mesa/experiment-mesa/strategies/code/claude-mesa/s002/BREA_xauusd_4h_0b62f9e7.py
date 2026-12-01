import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_canal": (8, 30, "int"),
    "frac_edad": (0.2, 0.7, "float"),
    "salida_barras": (3, 18, "int"),
}


def indicators(df, n_canal, frac_edad, salida_barras):
    high = df["high"]
    close = df["close"]

    canal_max = high.shift(1).rolling(window=n_canal, min_periods=n_canal).max()

    idx_pos = pd.Series(np.arange(len(df)), index=df.index)

    def _argmax_offset(window):
        # posicion (0-indexada desde el inicio de la ventana) del maximo
        return float(np.argmax(window.values))

    pos_max_rel = high.shift(1).rolling(window=n_canal, min_periods=n_canal).apply(
        _argmax_offset, raw=False
    )

    # edad de la barra que formo el maximo, medida en barras hacia atras
    # desde la barra actual (excluyendo la barra en curso).
    # la ventana usada es high.shift(1) con n_canal barras: posiciones
    # relativas 0..n_canal-1 corresponden a barras t-n_canal .. t-1
    # edad = n_canal - pos_max_rel
    edad = n_canal - pos_max_rel

    ruptura = close > canal_max

    out = pd.DataFrame(index=df.index)
    out["canal_max"] = canal_max
    out["edad"] = edad
    out["umbral_edad"] = frac_edad * n_canal
    out["ruptura"] = ruptura.astype(float)

    return out


def generate_signals(df, n_canal, frac_edad, salida_barras):
    ind = indicators(df, n_canal, frac_edad, salida_barras)

    canal_max = ind["canal_max"]
    edad = ind["edad"]
    umbral_edad = frac_edad * n_canal

    hora = df.index.hour if hasattr(df.index, "hour") else pd.Series(0, index=df.index)
    no_media_noche = pd.Series(hora, index=df.index) != 0

    condicion_entrada = (
        (df["close"] > canal_max)
        & (edad >= umbral_edad)
        & canal_max.notna()
        & edad.notna()
        & no_media_noche
    )

    entries = condicion_entrada.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    nivel_roto = np.where(entries.values, canal_max.values, np.nan)
    nivel_roto = pd.Series(nivel_roto, index=df.index).ffill()

    en_posicion = False
    barras_en_posicion = 0
    nivel_actual = np.nan

    entries_arr = entries.values
    close_arr = df["close"].values
    nivel_roto_arr = nivel_roto.values
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entries_arr[i]:
                en_posicion = True
                barras_en_posicion = 0
                nivel_actual = nivel_roto_arr[i]
        else:
            barras_en_posicion += 1
            salida_tiempo = barras_en_posicion >= salida_barras
            salida_fallo = close_arr[i] < nivel_actual
            if salida_tiempo or salida_fallo:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
                nivel_actual = np.nan

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits