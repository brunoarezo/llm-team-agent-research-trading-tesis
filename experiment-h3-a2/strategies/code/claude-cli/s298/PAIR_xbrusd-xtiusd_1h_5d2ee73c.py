import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ancla": (5, 10, "int"),
    "h_ini": (11, 14, "int"),
    "h_fin": (15, 18, "int"),
    "k_entrada": (1.0, 3.0, "float"),
    "k_salida": (0.2, 1.2, "float"),
}


def _prep(df_a, df_b, hora_ancla, h_ini, h_fin):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]
    diff = close_a - close_b

    horas = pd.Series(diff.index.hour, index=diff.index)
    fechas = pd.Series(diff.index.normalize(), index=diff.index)

    # Nivel de referencia: última barra cerrada antes de hora_ancla UTC, del mismo dia.
    ref = pd.Series(index=diff.index, dtype=float)
    ancla_por_dia = {}
    for ts, h in zip(diff.index, horas):
        dia = ts.normalize()
        if h < hora_ancla:
            ancla_por_dia[dia] = diff.loc[ts]

    ultimo_ancla = np.nan
    ultimo_dia = None
    for ts in diff.index:
        dia = ts.normalize()
        if dia != ultimo_dia:
            ultimo_dia = dia
        if dia in ancla_por_dia and horas.loc[ts] >= hora_ancla:
            ultimo_ancla = ancla_por_dia[dia]
        elif dia not in ancla_por_dia:
            pass
        ref.loc[ts] = ultimo_ancla

    desv = diff - ref
    vol = diff.diff().rolling(120, min_periods=20).std()
    zscore = desv / vol.replace(0, np.nan)

    en_ventana = (horas >= h_ini) & (horas < h_fin)

    return diff, ref, desv, vol, zscore, horas, fechas, en_ventana


def indicators(df_a, df_b, hora_ancla, h_ini, h_fin, k_entrada, k_salida):
    diff, ref, desv, vol, zscore, horas, fechas, en_ventana = _prep(
        df_a, df_b, hora_ancla, h_ini, h_fin
    )
    out = pd.DataFrame(index=diff.index)
    out["diff"] = diff
    out["ref"] = ref
    out["desv"] = desv
    out["vol"] = vol
    out["zscore"] = zscore
    out["hora"] = horas
    out["en_ventana"] = en_ventana
    return out


def generate_signals(df_a, df_b, hora_ancla, h_ini, h_fin, k_entrada, k_salida):
    diff, ref, desv, vol, zscore, horas, fechas, en_ventana = _prep(
        df_a, df_b, hora_ancla, h_ini, h_fin
    )

    z = zscore.fillna(0.0)
    valido = zscore.notna() & en_ventana

    entradas_largo = valido & (z <= -k_entrada)
    entradas_corto = valido & (z >= k_entrada)

    # Exclusividad garantizada por umbrales de signo opuesto (no pueden coexistir).
    dentro_banda_salida = zscore.notna() & (z.abs() <= k_salida)

    # Fin de ventana de solapamiento: primera barra fuera de la ventana tras haber
    # estado dentro (o el cambio de dia), usada como cierre forzoso.
    fin_ventana = pd.Series(False, index=diff.index)
    prev_en_ventana = en_ventana.shift(1, fill_value=False)
    fin_ventana = prev_en_ventana & (~en_ventana)

    salidas_largo = dentro_banda_salida | fin_ventana
    salidas_corto = dentro_banda_salida | fin_ventana

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    # Asegurar exclusividad estricta entre entrada largo y entrada corto.
    conflicto = entradas_largo & entradas_corto
    entradas_largo = entradas_largo & ~conflicto
    entradas_corto = entradas_corto & ~conflicto

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto