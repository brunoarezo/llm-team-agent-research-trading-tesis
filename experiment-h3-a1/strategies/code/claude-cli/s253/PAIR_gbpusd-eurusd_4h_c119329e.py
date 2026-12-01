import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "rango_n": (100, 500, "int"),
    "hold_max": (10, 80, "int"),
}


def _ratio_and_zscore(df_a, df_b, z_n):
    ratio = df_a["close"] / df_b["close"]
    media = ratio.rolling(window=z_n, min_periods=z_n).mean()
    desv = ratio.rolling(window=z_n, min_periods=z_n).std()
    zscore = (ratio - media) / desv.replace(0.0, np.nan)
    return ratio, media, desv, zscore


def _percentile_filtro(ratio, rango_n):
    pct_bajo = ratio.rolling(window=rango_n, min_periods=rango_n).quantile(0.10)
    pct_alto = ratio.rolling(window=rango_n, min_periods=rango_n).quantile(0.90)
    dentro_rango = (ratio >= pct_bajo) & (ratio <= pct_alto)
    return pct_bajo, pct_alto, dentro_rango


def indicators(df_a, df_b, z_n, z_entry, z_exit, rango_n, hold_max):
    idx = df_a.index
    ratio, media, desv, zscore = _ratio_and_zscore(df_a, df_b, z_n)
    pct_bajo, pct_alto, dentro_rango = _percentile_filtro(ratio, rango_n)

    out = pd.DataFrame(index=idx)
    out["ratio"] = ratio
    out["media"] = media
    out["desv"] = desv
    out["zscore"] = zscore
    out["pct_bajo"] = pct_bajo
    out["pct_alto"] = pct_alto
    out["dentro_rango"] = dentro_rango
    out["z_entry"] = z_entry
    out["z_exit"] = z_exit
    out["hold_max"] = hold_max
    return out


def generate_signals(df_a, df_b, z_n, z_entry, z_exit, rango_n, hold_max):
    idx = df_a.index
    n = len(idx)

    ratio, media, desv, zscore = _ratio_and_zscore(df_a, df_b, z_n)
    _, _, dentro_rango = _percentile_filtro(ratio, rango_n)

    z = zscore.to_numpy()
    ok_rango = dentro_rango.fillna(False).to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread
    estado = 0
    barras_en_pos = 0

    for i in range(n):
        zi = z[i]
        rango_i = ok_rango[i]
        z_valido = not math.isnan(zi) if zi is not None else False
        if isinstance(zi, float) and np.isnan(zi):
            z_valido = False
        else:
            z_valido = True

        if estado == 0:
            if z_valido and rango_i:
                if zi < -z_entry:
                    entradas_largo[i] = True
                    estado = 1
                    barras_en_pos = 0
                elif zi > z_entry:
                    entradas_corto[i] = True
                    estado = -1
                    barras_en_pos = 0
        elif estado == 1:
            barras_en_pos += 1
            salir = False
            if z_valido and zi >= -z_exit:
                salir = True
            elif not rango_i:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_largo[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            salir = False
            if z_valido and zi <= z_exit:
                salir = True
            elif not rango_i:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                salidas_corto[i] = True
                estado = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto