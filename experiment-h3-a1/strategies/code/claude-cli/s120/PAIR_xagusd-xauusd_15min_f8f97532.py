import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_dias": (5, 40, "int"),
    "min_bars": (2, 12, "int"),
    "umbral_z": (1.0, 3.0, "float"),
}


def _dia_actual(df):
    return df.index.normalize()


def _ret_acum_intradia(df, dia):
    """Retorno logaritmico acumulado desde la primera barra de cada dia."""
    log_ret = np.log(df["close"]).diff()
    log_ret = log_ret.where(dia == dia, log_ret)
    # Reinicia la suma acumulada en cada cambio de dia
    grp = log_ret.groupby(dia)
    ret_acum = grp.cumsum()
    # La primera barra de cada dia no tiene retorno valido (no hay referencia previa dentro del dia)
    primero = dia != dia.to_series().shift(1).values
    ret_acum = ret_acum.mask(pd.Series(primero, index=df.index), 0.0)
    return ret_acum.fillna(0.0)


def indicators(df_a, df_b, n_dias, min_bars, umbral_z):
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    dia = _dia_actual(a)

    ret_acum_a = _ret_acum_intradia(a, dia)
    ret_acum_b = _ret_acum_intradia(b, dia)

    d = ret_acum_a - ret_acum_b

    # Numero de barra dentro del dia (0 = primera barra del dia)
    bar_num = pd.Series(range(len(idx)), index=idx).groupby(dia).cumcount()

    # Desviacion tipica de d intradia usando SOLO dias previos completos.
    # Para cada dia, se calcula la desviacion tipica de d dentro de ese dia
    # (usando datos ya conocidos de ese dia hasta el momento), y para
    # normalizar la barra actual se usa el promedio de desviaciones de los
    # n_dias dias anteriores COMPLETOS (excluyendo el dia en curso).
    df_tmp = pd.DataFrame({"d": d.values, "dia": dia.values}, index=idx)
    std_por_dia = df_tmp.groupby("dia")["d"].std(ddof=0)

    dias_unicos = std_por_dia.index
    # Media movil de las desviaciones diarias de los n_dias dias previos,
    # excluyendo el dia actual (shift(1) sobre la serie de dias completos)
    std_ref_por_dia = std_por_dia.shift(1).rolling(window=n_dias, min_periods=n_dias).mean()

    std_ref = dia.map(std_ref_por_dia)
    std_ref = pd.Series(std_ref.values, index=idx)

    d_normalizado = d / std_ref.replace(0.0, np.nan)

    valido = (bar_num.values >= min_bars) & std_ref.notna().values & std_ref.gt(0).values

    out = pd.DataFrame(
        {
            "ret_acum_a": ret_acum_a.values,
            "ret_acum_b": ret_acum_b.values,
            "d": d.values,
            "std_ref": std_ref.values,
            "d_normalizado": d_normalizado.values,
            "bar_num": bar_num.values,
            "valido": valido,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, n_dias, min_bars, umbral_z):
    ind = indicators(df_a, df_b, n_dias, min_bars, umbral_z)
    idx = ind.index

    dz = ind["d_normalizado"]
    valido = ind["valido"]

    dia = df_a.loc[idx].index.normalize()
    bar_num = ind["bar_num"]

    # Ultima barra del dia: siguiente barra pertenece a otro dia (o es la ultima fila global)
    dia_arr = dia.values
    es_ultima_del_dia = np.empty(len(idx), dtype=bool)
    es_ultima_del_dia[:-1] = dia_arr[1:] != dia_arr[:-1]
    es_ultima_del_dia[-1] = True
    es_ultima_del_dia = pd.Series(es_ultima_del_dia, index=idx)

    barato = valido & (dz < -umbral_z)
    caro = valido & (dz > umbral_z)

    cruza_cero = valido & (dz.shift(1) * dz <= 0) & dz.shift(1).notna()

    entradas_largo = barato.fillna(False)
    entradas_corto = caro.fillna(False)

    salidas_largo = (cruza_cero | es_ultima_del_dia).fillna(False)
    salidas_corto = (cruza_cero | es_ultima_del_dia).fillna(False)

    # Garantizar exclusividad estricta entre entrada largo y entrada corto
    entradas_corto = entradas_corto & ~entradas_largo

    # Las entradas no deben coincidir con la propia señal de salida forzosa
    # de la ultima barra (no tiene sentido entrar y salir en la misma barra)
    entradas_largo = entradas_largo & ~es_ultima_del_dia.fillna(False)
    entradas_corto = entradas_corto & ~es_ultima_del_dia.fillna(False)

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto