import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 120, "int"),
    "dia_entrada": (0, 1, "int"),
    "dia_entrada_alt": (3, 4, "int"),
    "dia_salida": (0, 4, "int"),
    "hold_bars": (6, 30, "int"),
}


def _spread_ratio(df_a, df_b):
    common_idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_idx, "close"]
    close_b = df_b.loc[common_idx, "close"]
    r = np.log(close_a) - np.log(close_b)
    return r, common_idx


def indicators(df_a, df_b, n_ma, dia_entrada, dia_entrada_alt, dia_salida, hold_bars):
    r, common_idx = _spread_ratio(df_a, df_b)
    r_ma = r.rolling(window=n_ma, min_periods=n_ma).mean()
    dow = pd.Series(common_idx.dayofweek, index=common_idx)

    out = pd.DataFrame(index=common_idx)
    out["r"] = r
    out["r_ma"] = r_ma
    out["dow"] = dow
    out["por_debajo_media"] = r < r_ma
    out["por_encima_media"] = r > r_ma
    return out


def generate_signals(df_a, df_b, n_ma, dia_entrada, dia_entrada_alt, dia_salida, hold_bars):
    ind = indicators(df_a, df_b, n_ma, dia_entrada, dia_entrada_alt, dia_salida, hold_bars)
    idx = ind.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valid = ind["r_ma"].notna()

    dow = ind["dow"]
    # marca la primera barra de cada día de la semana objetivo (cambio de día)
    dow_shifted = dow.shift(1)
    primer_barra_dia = (dow != dow_shifted)

    es_entrada_largo_dia = primer_barra_dia & (dow == dia_entrada)
    es_entrada_corto_dia = primer_barra_dia & (dow == dia_entrada_alt)
    es_dia_salida = primer_barra_dia & (dow == dia_salida)

    cond_largo = valid & es_entrada_largo_dia & ind["por_debajo_media"]
    cond_corto = valid & es_entrada_corto_dia & ind["por_encima_media"]

    # si por casualidad dia_entrada == dia_entrada_alt y ambas condiciones se
    # cumplieran en la misma barra, se prioriza largo y se anula corto para
    # garantizar exclusividad
    cond_corto = cond_corto & (~cond_largo)

    entradas_largo = cond_largo.copy()
    entradas_corto = cond_corto.copy()

    n = len(idx)
    en_posicion_largo = False
    en_posicion_corto = False
    barras_desde_entrada = 0

    sal_largo = np.zeros(n, dtype=bool)
    sal_corto = np.zeros(n, dtype=bool)
    ent_largo_arr = entradas_largo.values
    ent_corto_arr = entradas_corto.values
    dia_salida_arr = es_dia_salida.values

    for i in range(n):
        if en_posicion_largo:
            barras_desde_entrada += 1
            if barras_desde_entrada >= hold_bars or dia_salida_arr[i]:
                sal_largo[i] = True
                en_posicion_largo = False
                barras_desde_entrada = 0
        elif en_posicion_corto:
            barras_desde_entrada += 1
            if barras_desde_entrada >= hold_bars or dia_salida_arr[i]:
                sal_corto[i] = True
                en_posicion_corto = False
                barras_desde_entrada = 0

        if not en_posicion_largo and not en_posicion_corto:
            if ent_largo_arr[i]:
                en_posicion_largo = True
                barras_desde_entrada = 0
            elif ent_corto_arr[i]:
                en_posicion_corto = True
                barras_desde_entrada = 0

    salidas_largo = pd.Series(sal_largo, index=idx)
    salidas_corto = pd.Series(sal_corto, index=idx)

    # evitar entrar y salir en la misma barra de forma contradictoria,
    # y asegurar exclusividad total entre las cuatro series
    entradas_largo = entradas_largo & (~salidas_largo) & (~entradas_corto)
    entradas_corto = entradas_corto & (~salidas_corto) & (~entradas_largo)
    salidas_largo = salidas_largo & (~entradas_largo)
    salidas_corto = salidas_corto & (~entradas_corto)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto