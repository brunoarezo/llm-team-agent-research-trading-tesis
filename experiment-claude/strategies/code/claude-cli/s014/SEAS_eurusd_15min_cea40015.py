import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "m_barras_prefijado": (2, 8, "int"),
    "umbral_pre": (0.03, 0.20, "float"),
    "k_volumen": (1.0, 3.0, "float"),
    "ventana_mediana": (10, 40, "int"),
    "horas_salida": (2, 8, "int"),
}


def _pre_fix_window_agg(df, m_barras_prefijado):
    """
    Para cada barra, calcula el retorno acumulado y el volumen agregado de
    las M barras de 15min inmediatamente anteriores (ventana ya cerrada,
    sin incluir la barra actual). No usa información futura: rolling().sum()
    sobre columnas ya shifteadas hacia atrás.
    """
    ret_1bar = df["close"].pct_change()
    # suma de retornos de las M barras previas cerradas (excluye la barra actual)
    ret_pre = ret_1bar.rolling(window=m_barras_prefijado, min_periods=m_barras_prefijado).sum().shift(1)
    vol_pre = df["volume"].rolling(window=m_barras_prefijado, min_periods=m_barras_prefijado).sum().shift(1)
    # minimo de la ventana pre-fijado (para la salida por stop)
    min_pre = df["low"].rolling(window=m_barras_prefijado, min_periods=m_barras_prefijado).min().shift(1)
    return ret_pre, vol_pre, min_pre


def indicators(df, m_barras_prefijado, umbral_pre, k_volumen, ventana_mediana, horas_salida):
    idx = df.index
    hora = idx.hour
    minuto = idx.minute

    es_fijado = (hora == 16) & (minuto == 0)

    ret_pre, vol_pre, min_pre = _pre_fix_window_agg(df, m_barras_prefijado)

    # Mediana movil del volumen agregado pre-fijado, evaluada SOLO en las
    # barras de fijado, usando las 'ventana_mediana' sesiones previas a esa
    # misma hora (evita mezclar con volumen de otras horas del dia).
    vol_pre_en_fijado = vol_pre.where(es_fijado)
    # ffill dentro de la serie de solo-fijados y luego rolling median sobre
    # esos valores ya conocidos (cada valor corresponde a un dia anterior
    # distinto), shift(1) para excluir el valor del propio dia actual.
    vol_pre_fijado_serie = vol_pre_en_fijado.dropna()
    mediana_vol_fijado = vol_pre_fijado_serie.rolling(
        window=ventana_mediana, min_periods=max(3, ventana_mediana // 3)
    ).median().shift(1)
    # Reindexar de vuelta al indice completo del df (solo tendra valores
    # validos en las barras de fijado; el resto queda NaN, lo cual es
    # correcto porque la senal solo se evalua en esas barras)
    mediana_vol = mediana_vol_fijado.reindex(idx)

    ind = pd.DataFrame(index=idx)
    ind["es_fijado"] = es_fijado.astype(int)
    ind["ret_pre_fijado"] = ret_pre
    ind["vol_pre_fijado"] = vol_pre
    ind["min_pre_fijado"] = min_pre
    ind["mediana_vol_fijado"] = mediana_vol
    ind["ratio_volumen"] = ind["vol_pre_fijado"] / ind["mediana_vol_fijado"]
    return ind


def generate_signals(df, m_barras_prefijado, umbral_pre, k_volumen, ventana_mediana, horas_salida):
    ind = indicators(df, m_barras_prefijado, umbral_pre, k_volumen, ventana_mediana, horas_salida)

    idx = df.index
    hora = idx.hour
    minuto = idx.minute

    es_fijado = ind["es_fijado"].astype(bool)

    cond_direccion = ind["ret_pre_fijado"] > (umbral_pre / 100.0)
    cond_volumen = ind["ratio_volumen"] > k_volumen

    entries = es_fijado & cond_direccion & cond_volumen
    entries = entries.fillna(False)

    # --- Salidas ---
    # 1) Cierre forzoso por horario: a partir de las 18:00 hora de Londres
    #    (H fijo del contexto). Se combina con horas_salida como limite
    #    adicional de tiempo maximo en la posicion.
    cierre_horario = (hora == 18) & (minuto == 0)

    # 2) Salida por tiempo: horas_salida horas despues de la entrada
    #    (horas_salida * 4 barras de 15min, ya que H=4 equivale a 1 hora).
    barras_max = horas_salida * 4

    # 3) Salida si el precio cae por debajo del minimo de la ventana
    #    pre-fijado vigente en el momento de la entrada. Propagamos ese
    #    minimo hacia adelante desde la barra de entrada usando ffill,
    #    solo con datos ya conocidos en el momento de la entrada (no futuro).
    min_ref = ind["min_pre_fijado"].where(entries).ffill()
    stop_min = df["close"] < min_ref

    n = len(df)
    exits = pd.Series(False, index=idx)

    barras_desde_entrada = pd.Series(np.nan, index=idx)
    contador = np.nan
    contadores = np.full(n, np.nan)
    entries_arr = entries.to_numpy()
    for i in range(n):
        if entries_arr[i]:
            contador = 0
        elif not np.isnan(contador):
            contador += 1
        contadores[i] = contador
    barras_desde_entrada = pd.Series(contadores, index=idx)

    salida_tiempo = barras_desde_entrada >= barras_max

    exits = (salida_tiempo | cierre_horario | stop_min).fillna(False)
    # Nunca marcar salida en la misma barra en que se abre la entrada
    exits = exits & (~entries)

    return entries, exits