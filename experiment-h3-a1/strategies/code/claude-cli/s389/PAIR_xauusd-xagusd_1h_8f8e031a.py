import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "pct_regimen": (50.0, 95.0, "float"),
    "max_barras": (10, 200, "int"),
}


def _spread_zscore(df_a, df_b, ventana):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    s = np.log(close_a) - np.log(close_b)
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (s - media) / desv

    return idx, s, media, desv, z


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, pct_regimen, max_barras):
    idx, s, media, desv, z = _spread_zscore(df_a, df_b, ventana)

    percentil_regimen = desv.rolling(window=500, min_periods=ventana).quantile(
        pct_regimen / 100.0
    )
    regimen_ok = desv <= percentil_regimen

    out = pd.DataFrame(
        {
            "log_ratio": s,
            "media_movil": media,
            "desv_movil": desv,
            "zscore": z,
            "umbral_regimen": percentil_regimen,
            "regimen_estable": regimen_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, pct_regimen, max_barras):
    idx, s, media, desv, z = _spread_zscore(df_a, df_b, ventana)

    percentil_regimen = desv.rolling(window=500, min_periods=ventana).quantile(
        pct_regimen / 100.0
    )
    regimen_ok = (desv <= percentil_regimen).fillna(False)

    z_valido = z.notna()

    entradas_largo = z_valido & regimen_ok & (z <= -umbral_entrada)
    entradas_corto = z_valido & regimen_ok & (z >= umbral_entrada)

    # Exclusividad estricta entre entradas largo/corto (no debería solaparse
    # por construcción ya que umbral_entrada > 0, pero se refuerza igual).
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    salidas_largo = z_valido & (z >= -umbral_salida)
    salidas_corto = z_valido & (z <= umbral_salida)

    # Tope de tiempo: cuenta barras consecutivas en posición simulando el
    # ciclo entrada->salida sin usar información futura.
    n = len(idx)
    en_largo = False
    en_corto = False
    barras_en_pos = 0

    salidas_largo_arr = salidas_largo.to_numpy().copy()
    salidas_corto_arr = salidas_corto.to_numpy().copy()
    entradas_largo_arr = entradas_largo.to_numpy()
    entradas_corto_arr = entradas_corto.to_numpy()

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if salidas_largo_arr[i] or barras_en_pos >= max_barras:
                salidas_largo_arr[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if salidas_corto_arr[i] or barras_en_pos >= max_barras:
                salidas_corto_arr[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if entradas_largo_arr[i]:
                en_largo = True
                barras_en_pos = 0
            elif entradas_corto_arr[i]:
                en_corto = True
                barras_en_pos = 0

    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto