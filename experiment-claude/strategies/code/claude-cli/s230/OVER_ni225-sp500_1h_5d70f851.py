import pandas as pd
import numpy as np

# Constantes de calendario del contado japonés (declaradas, no parametrizadas).
# Se asume que el índice horario de ni225 está expresado en la referencia horaria
# local de la sesión (convención habitual de los datasets de backtest usados aquí):
# apertura 09:00, cierre 15:00.
NIKKEI_HORA_CIERRE = 15
NIKKEI_HORA_APERTURA = 9

PARAM_SPACE = {
    "n_ref": (5, 60, "int"),
    "umbral_riesgo": (0.005, 0.05, "float"),
    "hold_bars": (2, 30, "int"),
}


def _alinear_asof(serie, indice_destino):
    """Alinea `serie` (indexada por su propio calendario) sobre `indice_destino`
    tomando, para cada marca temporal destino, el último valor conocido de
    `serie` en o antes de esa marca (direction="backward"). Es una alineación
    estrictamente causal: nunca usa un valor con timestamp posterior."""
    izquierda = pd.DataFrame({"ts": pd.DatetimeIndex(indice_destino)})
    derecha = pd.DataFrame({"ts": pd.DatetimeIndex(serie.index), "valor": serie.to_numpy()})
    izquierda = izquierda.sort_values("ts")
    derecha = derecha.sort_values("ts")
    combinado = pd.merge_asof(izquierda, derecha, on="ts", direction="backward")
    combinado = combinado.set_index("ts")
    return combinado["valor"].reindex(indice_destino)


def indicators(df_a, df_b, n_ref, umbral_riesgo, hold_bars):
    # df_a = ni225, df_b = sp500
    ret_b = df_b["close"].pct_change(n_ref)
    ret_b_alineado = _alinear_asof(ret_b, df_a.index)

    hora = df_a.index.hour
    es_cierre_jst = pd.Series(hora == NIKKEI_HORA_CIERRE, index=df_a.index)
    es_apertura_jst = pd.Series(hora == NIKKEI_HORA_APERTURA, index=df_a.index)

    # holgura_riesgo > 0  <=>  ret_sp500 > -umbral_riesgo (no hay liquidación fuerte)
    holgura_riesgo = ret_b_alineado + float(umbral_riesgo)

    out = pd.DataFrame(
        {
            "ret_sp500_n_ref": ret_b_alineado,
            "holgura_riesgo": holgura_riesgo,
            "es_cierre_jst": es_cierre_jst.astype(float),
            "es_apertura_jst": es_apertura_jst.astype(float),
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, n_ref, umbral_riesgo, hold_bars):
    ind = indicators(df_a, df_b, n_ref, umbral_riesgo, hold_bars)

    n = len(df_a)
    es_cierre = (ind["es_cierre_jst"].to_numpy() > 0.5)
    es_apertura = (ind["es_apertura_jst"].to_numpy() > 0.5)
    holgura = ind["holgura_riesgo"].to_numpy()
    # holgura > 0  <=>  ret_sp500 > -umbral_riesgo ; NaN produce False de forma natural
    condicion_riesgo_ok = holgura > 0.0

    hold = int(hold_bars)
    if hold < 1:
        hold = 1

    # Arrays booleanos recién creados (writable): evita el error de asignar
    # sobre buffers de solo lectura derivados de .values/.to_numpy() de pandas.
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)   # estrategia direccional: nunca corto el spread
    salidas_corto = np.zeros(n, dtype=bool)

    en_posicion = False
    barra_entrada = -1

    for i in range(n):
        if not en_posicion:
            if es_cierre[i] and condicion_riesgo_ok[i]:
                entradas_largo[i] = True
                en_posicion = True
                barra_entrada = i
        else:
            barras_transcurridas = i - barra_entrada
            if es_apertura[i] or barras_transcurridas >= hold:
                salidas_largo[i] = True
                en_posicion = False
                barra_entrada = -1

    entradas_largo_s = pd.Series(entradas_largo, index=df_a.index)
    salidas_largo_s = pd.Series(salidas_largo, index=df_a.index)
    entradas_corto_s = pd.Series(entradas_corto, index=df_a.index)
    salidas_corto_s = pd.Series(salidas_corto, index=df_a.index)

    return entradas_largo_s, salidas_largo_s, entradas_corto_s, salidas_corto_s