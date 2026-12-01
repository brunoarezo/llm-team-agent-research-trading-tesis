import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (12, 20, "int"),
    "hora_salida": (4, 12, "int"),
    "hold_max": (36, 84, "int"),
    "exigir_retorno_no_cero": (0, 1, "int"),
}


def _week_return_hasta_barra(df):
    # Retorno acumulado desde la primera barra de la semana ISO en curso
    # hasta la barra actual (usando solo close de barras ya cerradas).
    semana = df.index.isocalendar().week
    anio = df.index.isocalendar().year
    clave_semana = anio.astype(str) + "-" + semana.astype(str)
    primer_close_semana = df["close"].groupby(clave_semana).transform("first")
    retorno = (df["close"] - primer_close_semana) / primer_close_semana
    return retorno


def indicators(df, hora_entrada, hora_salida, hold_max, exigir_retorno_no_cero):
    dow = df.index.dayofweek  # lunes=0, viernes=4
    hora = df.index.hour

    es_viernes_entrada = (dow == 4) & (hora == hora_entrada)
    es_lunes_salida = (dow == 0) & (hora == hora_salida)
    retorno_semana = _week_return_hasta_barra(df)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["hora"] = hora
    out["es_viernes_entrada"] = es_viernes_entrada.astype(int)
    out["es_lunes_salida"] = es_lunes_salida.astype(int)
    out["retorno_semana_actual"] = retorno_semana
    return out


def generate_signals(df, hora_entrada, hora_salida, hold_max, exigir_retorno_no_cero):
    dow = df.index.dayofweek
    hora = df.index.hour

    es_viernes_entrada = (dow == 4) & (hora == hora_entrada)

    if exigir_retorno_no_cero == 1:
        retorno_semana = _week_return_hasta_barra(df)
        filtro_retorno = retorno_semana != 0
    else:
        filtro_retorno = pd.Series(True, index=df.index)

    entradas = es_viernes_entrada & filtro_retorno

    es_lunes_salida = (dow == 0) & (hora == hora_salida)

    n = len(df)
    idx_pos = np.arange(n)
    entrada_idx = idx_pos[entradas.values]

    salidas = np.zeros(n, dtype=bool)
    lunes_salida_pos = set(idx_pos[es_lunes_salida.values])

    for i_entry in entrada_idx:
        # Buscar la primera barra de "lunes a hora_salida" estrictamente
        # posterior a la entrada, dentro de un horizonte razonable.
        limite = min(n - 1, i_entry + hold_max + 24)
        candidatos = [
            j for j in lunes_salida_pos
            if i_entry < j <= limite
        ]
        if candidatos:
            j_salida = min(candidatos)
        else:
            # No hay barra de lunes disponible (festivo/hueco de datos):
            # salir tras hold_max barras desde la entrada.
            j_salida = min(n - 1, i_entry + hold_max)
        salidas[j_salida] = True

    entradas_out = pd.Series(entradas.values, index=df.index)
    salidas_out = pd.Series(salidas, index=df.index)
    return entradas_out, salidas_out