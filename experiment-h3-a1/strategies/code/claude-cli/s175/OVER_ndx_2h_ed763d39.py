import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "act_n": (10, 60, "int"),
    "max_act_rel": (0.7, 1.8, "float"),
    "min_ret_dia": (-0.03, 0.0, "float"),
    "hora_cierre": (18, 23, "int"),
    "hora_apertura": (13, 17, "int"),
}


def _session_id(idx):
    # Un identificador de sesion de contado que agrupa las barras intradia
    # por dia calendario. Cada dia natural es una sesion (no se cruza medianoche).
    return idx.normalize()


def indicators(df, periodo=None, act_n=20, max_act_rel=1.2, min_ret_dia=-0.01,
                hora_cierre=20, hora_apertura=15):
    pass


def indicators(df, act_n, max_act_rel, min_ret_dia, hora_cierre, hora_apertura):
    # Devuelve un DataFrame con los valores continuos intermedios:
    # - es_barra_cierre / es_barra_apertura: marca estructural de barras
    # - vol_sesion: volumen (tics) acumulado de la sesion en curso, conocido
    #   solo al llegar a la barra de cierre (suma de todas las barras de esa
    #   sesion hasta esa barra inclusive)
    # - vol_mediana_hist: mediana de vol_sesion de las ultimas act_n sesiones
    #   *anteriores* (sin incluir la sesion actual)
    # - ret_sesion: retorno intradia de la sesion (close de la barra de cierre
    #   / open de la primera barra de esa sesion - 1)
    out = pd.DataFrame(index=df.index)

    hora = df.index.hour
    ses = _session_id(df.index)

    es_cierre = (hora == hora_cierre)
    es_apertura = (hora == hora_apertura)

    out["es_barra_cierre"] = es_cierre
    out["es_barra_apertura"] = es_apertura

    # Volumen acumulado dentro de cada sesion, barra a barra (causal: solo
    # usa barras ya vistas de la misma sesion).
    vol_acum_sesion = df.groupby(ses)["volume"].cumsum()
    out["vol_sesion_acum"] = vol_acum_sesion

    # Open de la primera barra de cada sesion, propagado hacia adelante
    # dentro de la sesion (solo usa informacion ya conocida al llegar a
    # cada barra).
    open_primera = df.groupby(ses)["open"].transform("first")
    out["open_primera_sesion"] = open_primera

    # Retorno intradia acumulado hasta cada barra (causal), respecto a la
    # apertura de la sesion. En la barra de cierre representa el retorno
    # completo de la sesion.
    out["ret_intradia_acum"] = df["close"] / open_primera - 1.0

    # Serie por-dia (una fila por sesion) del volumen total final de esa
    # sesion y del retorno final de esa sesion, tomados solo en la barra de
    # cierre (que es la unica que conoce ambos valores completos).
    vol_sesion_final = out["vol_sesion_acum"].where(es_cierre)
    ret_sesion_final = out["ret_intradia_acum"].where(es_cierre)

    # Propagamos hacia adelante el ultimo valor de sesion COMPLETADA
    # conocido (ffill causal, nunca bfill). Esto da, en cualquier barra
    # posterior a un cierre, el vol/ret de la ultima sesion cerrada.
    vol_sesion_completada = vol_sesion_final.ffill()
    ret_sesion_completada = ret_sesion_final.ffill()

    # Para que la mediana historica no incluya la sesion actual, se calcula
    # sobre la serie de vol_sesion_final DESPLAZADA una posicion en el eje
    # de "sesiones cerradas" (equivalente a excluir el valor en curso).
    # Se construye una serie compacta con un valor por sesion (el de la
    # barra de cierre), se le hace shift(1) sobre ese eje reducido y luego
    # se reexpande con reindex/ffill, todo con datos estrictamente pasados.
    por_sesion = vol_sesion_final.dropna()
    por_sesion_prev = por_sesion.shift(1)
    mediana_por_sesion = por_sesion_prev.rolling(window=act_n, min_periods=max(3, act_n // 3)).median()
    vol_mediana_hist = mediana_por_sesion.reindex(df.index, method="ffill")

    out["vol_sesion_completada"] = vol_sesion_completada
    out["ret_sesion_completada"] = ret_sesion_completada
    out["vol_mediana_hist"] = vol_mediana_hist

    return out


def generate_signals(df, act_n, max_act_rel, min_ret_dia, hora_cierre, hora_apertura):
    ind = indicators(df, act_n, max_act_rel, min_ret_dia, hora_cierre, hora_apertura)

    es_cierre = ind["es_barra_cierre"]
    es_apertura = ind["es_barra_apertura"]

    filtro_actividad = ind["vol_sesion_completada"] < (max_act_rel * ind["vol_mediana_hist"])
    filtro_retorno = ind["ret_sesion_completada"] > min_ret_dia

    datos_validos = ind["vol_mediana_hist"].notna() & ind["vol_sesion_completada"].notna() & ind["ret_sesion_completada"].notna()

    entries = es_cierre & filtro_actividad & filtro_retorno & datos_validos
    exits = es_apertura

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits