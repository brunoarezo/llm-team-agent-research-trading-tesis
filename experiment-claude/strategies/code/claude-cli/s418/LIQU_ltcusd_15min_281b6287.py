import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (0, 8, "int"),
    "ancho_ventana": (2, 8, "int"),
    "n_caida": (2, 10, "int"),
    "k_caida": (1.5, 6.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, hora_ini, ancho_ventana, n_caida, k_caida, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    n_atr = 14
    tr = (high - low) / close
    atr = tr.rolling(n_atr).mean()

    ret_caida = close / close.shift(n_caida) - 1

    roll_min_low = low.rolling(n_caida).min()
    roll_max_high = high.rolling(n_caida).max()
    rango = roll_max_high - roll_min_low
    umbral_tercio_inferior = roll_min_low + 0.33 * rango

    vol_mediana = volume.rolling(96).median()

    hora = df.index.hour
    hora_ini_mod = hora_ini % 24
    horas_ventana = [(hora_ini_mod + i) % 24 for i in range(ancho_ventana)]
    en_ventana = pd.Series(hora, index=df.index).isin(horas_ventana)

    nivel_objetivo_salida = close.shift(n_caida)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_caida"] = ret_caida
    out["umbral_caida"] = -k_caida * atr
    out["umbral_tercio_inferior"] = umbral_tercio_inferior
    out["vol_mediana"] = vol_mediana
    out["en_ventana"] = en_ventana
    out["nivel_objetivo_salida"] = nivel_objetivo_salida

    return out


def generate_signals(df, hora_ini, ancho_ventana, n_caida, k_caida, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ind = indicators(df, hora_ini, ancho_ventana, n_caida, k_caida, hold_bars)

    cond_ventana = ind["en_ventana"]
    cond_caida = ind["ret_caida"] < ind["umbral_caida"]
    cond_tercio = close < ind["umbral_tercio_inferior"]
    cond_volumen = volume > ind["vol_mediana"]

    valid = ind["atr"].notna() & ind["ret_caida"].notna() & ind["umbral_tercio_inferior"].notna() & ind["vol_mediana"].notna()

    señal_entrada_bruta = cond_ventana & cond_caida & cond_tercio & cond_volumen & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    nivel_objetivo = ind["nivel_objetivo_salida"].values
    close_vals = close.values
    señal_vals = señal_entrada_bruta.values

    en_posicion = False
    barra_entrada = -1
    nivel_salida_objetivo = np.nan

    for i in range(n):
        if en_posicion:
            barras_transcurridas = i - barra_entrada
            condicion_tiempo = barras_transcurridas >= hold_bars
            condicion_recuperacion = (
                not np.isnan(nivel_salida_objetivo) and close_vals[i] >= nivel_salida_objetivo
            )
            if condicion_tiempo or condicion_recuperacion:
                exits.iloc[i] = True
                en_posicion = False
                barra_entrada = -1
                nivel_salida_objetivo = np.nan
        else:
            if señal_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                barra_entrada = i
                nivel_salida_objetivo = nivel_objetivo[i]

    return entries, exits