import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_rel": (0.003, 0.05, "float"),   # umbral de dislocación relativa diaria (en retorno, p.ej. 0.01 = 1%)
    "n_std": (10, 60, "int"),               # ventana (en días de sesión) para el filtro de dispersión de rel
    "hora_corte": (11, 15, "int"),          # hora (0-23) de la barra de decisión al final de la sesión
    "hora_salida": (9, 13, "int"),          # hora (0-23) objetivo de salida al día siguiente
    "hold_dias": (1, 5, "int"),             # máximo de días de sesión que se mantiene la posición
}


def _prep(df_a, df_b, hora_corte):
    """Alinea ambos marcos y calcula las series base causales."""
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    day_key = pd.Series(idx.date, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    open_a_dia = a["open"].groupby(day_key).transform("first")
    open_b_dia = b["open"].groupby(day_key).transform("first")

    ret_dia_a = a["close"] / open_a_dia - 1.0
    ret_dia_b = b["close"] / open_b_dia - 1.0
    rel = ret_dia_a - ret_dia_b

    es_corte = hour == hora_corte

    return idx, day_key, hour, ret_dia_a, ret_dia_b, rel, es_corte


def indicators(df_a, df_b, umbral_rel, n_std, hora_corte, hora_salida, hold_dias):
    idx, day_key, hour, ret_dia_a, ret_dia_b, rel, es_corte = _prep(df_a, df_b, hora_corte)

    # Valor de rel únicamente en la barra de corte de cada día, NaN el resto.
    rel_corte = rel.where(es_corte)

    # Serie diaria (una entrada por día) con el valor de corte de ese día.
    rel_corte_diario = rel_corte.dropna()
    rel_corte_diario.index = day_key.loc[rel_corte_diario.index]
    rel_corte_diario = rel_corte_diario.groupby(level=0).last()

    # Desviación estándar de los últimos n_std días de corte, usando SOLO días
    # ya cerrados anteriores (shift(1)) para no incurrir en look-ahead.
    std_diario = rel_corte_diario.rolling(n_std, min_periods=n_std).std().shift(1)

    # Se propaga el valor (constante durante todo el día) a la resolución horaria.
    std_rel = day_key.map(std_diario)
    std_rel.index = idx

    out = pd.DataFrame(index=idx)
    out["ret_dia_a"] = ret_dia_a
    out["ret_dia_b"] = ret_dia_b
    out["rel"] = rel
    out["rel_corte"] = rel_corte
    out["std_rel"] = std_rel
    out["es_corte"] = es_corte
    out["hora"] = hour
    return out


def generate_signals(df_a, df_b, umbral_rel, n_std, hora_corte, hora_salida, hold_dias):
    ind = indicators(df_a, df_b, umbral_rel, n_std, hora_corte, hora_salida, hold_dias)
    idx = ind.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    day_key = pd.Series(idx.date, index=idx)
    dias_unicos = pd.Index(pd.unique(day_key.values))
    dia_a_ordinal = {d: i for i, d in enumerate(dias_unicos)}

    hora_arr = ind["hora"].to_numpy()
    dia_arr = day_key.to_numpy()
    rel_arr = ind["rel"].to_numpy(dtype=float)
    rel_corte_arr = ind["rel_corte"].to_numpy(dtype=float)
    std_arr = ind["std_rel"].to_numpy(dtype=float)

    posicion = 0  # 0 = plano, 1 = largo el spread, -1 = corto el spread
    dia_entrada_ord = None

    for i in range(n):
        h = hora_arr[i]
        d = dia_arr[i]
        r = rel_arr[i]
        rc = rel_corte_arr[i]
        sd = std_arr[i]

        if posicion == 0:
            es_barra_corte = (h == hora_corte) and not math.isnan(rc) and not math.isnan(sd)
            if es_barra_corte and sd > 0.0:
                if rc < -umbral_rel:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    dia_entrada_ord = dia_a_ordinal[d]
                elif rc > umbral_rel:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    dia_entrada_ord = dia_a_ordinal[d]
        else:
            dias_transcurridos = dia_a_ordinal[d] - dia_entrada_ord
            max_hold_alcanzado = dias_transcurridos >= hold_dias
            hora_salida_alcanzada = (dias_transcurridos >= 1) and (h == hora_salida)

            if posicion == 1:
                convergencia = (not math.isnan(r)) and (r >= 0.0)
                if convergencia or hora_salida_alcanzada or max_hold_alcanzado:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    dia_entrada_ord = None
            elif posicion == -1:
                convergencia = (not math.isnan(r)) and (r <= 0.0)
                if convergencia or hora_salida_alcanzada or max_hold_alcanzado:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    dia_entrada_ord = None

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto