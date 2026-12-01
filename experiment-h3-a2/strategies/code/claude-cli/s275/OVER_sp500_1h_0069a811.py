import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (8, 11, "int"),
    "hora_cierre": (14, 17, "int"),
    "umbral_ret": (0.001, 0.01, "float"),
    "hold_max": (12, 40, "int"),
}


def _sesion_return(df, hora_apertura, hora_cierre):
    """Retorno de la sesion diurna: desde el cierre de la barra de apertura
    de contado hasta el cierre de la barra actual, calculado dia a dia
    usando solo barras ya cerradas."""
    idx = df.index
    horas = idx.hour
    dias = idx.normalize()

    close = df["close"]

    # Cierre de la barra de apertura de contado, propagado hacia adelante
    # dentro de cada dia (ffill), nunca hacia atras.
    open_bar_close = close.where(horas == hora_apertura)
    open_bar_close = open_bar_close.groupby(dias).ffill()

    ret_sesion = (close - open_bar_close) / open_bar_close
    return ret_sesion, dias, horas


def indicators(df, hora_apertura, hora_cierre, umbral_ret, hold_max):
    ret_sesion, dias, horas = _sesion_return(df, hora_apertura, hora_cierre)

    es_barra_cierre = pd.Series(horas == hora_cierre, index=df.index)
    es_barra_apertura = pd.Series(horas == hora_apertura, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_sesion_diurna"] = ret_sesion
    out["es_barra_cierre_contado"] = es_barra_cierre.astype(float)
    out["es_barra_apertura_contado"] = es_barra_apertura.astype(float)
    out["dia"] = dias
    return out


def generate_signals(df, hora_apertura, hora_cierre, umbral_ret, hold_max):
    ind = indicators(df, hora_apertura, hora_cierre, umbral_ret, hold_max)

    ret_sesion = ind["ret_sesion_diurna"]
    es_barra_cierre = ind["es_barra_cierre_contado"].astype(bool)
    es_barra_apertura = ind["es_barra_apertura_contado"].astype(bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    ret_vals = ret_sesion.to_numpy()
    cierre_vals = es_barra_cierre.to_numpy()
    apertura_vals = es_barra_apertura.to_numpy()

    condicion_entrada = cierre_vals & (ret_vals <= -umbral_ret) & ~np.isnan(ret_vals)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            # Salida en la apertura de contado del dia siguiente
            if apertura_vals[i]:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue
            # Salida forzosa por tiempo maximo
            if barras_en_posicion >= hold_max:
                exits[i] = True
                en_posicion = False
                barras_en_posicion = 0
                continue

        if not en_posicion and condicion_entrada[i]:
            entries[i] = True
            en_posicion = True
            barras_en_posicion = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits