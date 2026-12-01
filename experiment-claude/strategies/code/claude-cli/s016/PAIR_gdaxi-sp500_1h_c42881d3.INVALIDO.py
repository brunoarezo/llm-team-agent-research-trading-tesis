import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 120, "int"),
    "umbral_z": (1.0, 3.0, "float"),
}

_HORA_REF = 13
_HORA_INICIO = 14
_HORA_FIN = 17


def _preparar(df_a, df_b):
    idx = df_a.index.intersection(df_b.index).sort_values()
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)
    dia = idx.normalize()
    hora = idx.hour

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    es_ref = pd.Series(hora == _HORA_REF, index=idx)
    # el valor de referencia (cierre de 13:00) solo se propaga hacia
    # adelante dentro del mismo día: nunca usa información futura.
    ref_a = log_a.where(es_ref).groupby(dia).ffill()
    ref_b = log_b.where(es_ref).groupby(dia).ffill()

    en_ventana = pd.Series((hora >= _HORA_INICIO) & (hora <= _HORA_FIN), index=idx)
    en_cierre = pd.Series(hora == _HORA_FIN, index=idx)

    ret_a = (log_a - ref_a).where(en_ventana)
    ret_b = (log_b - ref_b).where(en_ventana)
    d = ret_a - ret_b

    return idx, dia, en_ventana, en_cierre, ret_a, ret_b, d


def _sigma_diferencial(d, dia, ventana):
    # sigma se calcula EXCLUSIVAMENTE con diferenciales de días ya
    # cerrados (nunca con el día en curso ni con días posteriores).
    d_valido = d.dropna()
    if d_valido.empty:
        return pd.Series(np.nan, index=d.index)
    dia_valido = d_valido.index.normalize()
    ultimo_diario = d_valido.groupby(dia_valido).last().sort_index()
    # shift(1) a nivel diario: el sigma vigente en el día D solo
    # incorpora los últimos `ventana` días estrictamente anteriores a D.
    sigma_diaria = ultimo_diario.rolling(ventana, min_periods=ventana).std().shift(1)
    sigma = pd.Series(dia.map(sigma_diaria).to_numpy(), index=d.index)
    return sigma


def _cruce_cero(d):
    dia_key = d.index.normalize()
    # el valor previo solo se toma dentro del mismo día (la ventana
    # arranca en cero cada día, no hay continuidad entre sesiones).
    d_prev = d.groupby(dia_key).shift(1)
    cruce = (d_prev * d < 0) | (d_prev.notna() & d.notna() & (d == 0))
    return cruce.fillna(False)


def indicators(df_a, df_b, ventana, umbral_z):
    idx, dia, en_ventana, en_cierre, ret_a, ret_b, d = _preparar(df_a, df_b)
    sigma = _sigma_diferencial(d, dia, ventana)
    zscore = d / sigma
    cruce_cero = _cruce_cero(d)

    out = pd.DataFrame(index=idx)
    out["ret_acum_gdaxi"] = ret_a
    out["ret_acum_sp500"] = ret_b
    out["d"] = d
    out["sigma"] = sigma
    out["zscore"] = zscore
    out["cruce_cero"] = cruce_cero
    out["en_ventana"] = en_ventana
    out["en_cierre"] = en_cierre
    return out


def generate_signals(df_a, df_b, ventana, umbral_z):
    idx, dia, en_ventana, en_cierre, ret_a, ret_b, d = _preparar(df_a, df_b)
    sigma = _sigma_diferencial(d, dia, ventana)
    cruce_cero = _cruce_cero(d)

    ventana_entrada = en_ventana & (~en_cierre)
    sigma_valida = sigma.notna() & (sigma > 0)
    d_valido = d.notna()

    barato = ventana_entrada & sigma_valida & d_valido & (d < -umbral_z * sigma)
    caro = ventana_entrada & sigma_valida & d_valido & (d > umbral_z * sigma)

    salida_generica = ((cruce_cero | en_cierre) & en_ventana).fillna(False)

    entradas_largo = (barato.fillna(False) & (~salida_generica))
    entradas_corto = (caro.fillna(False) & (~salida_generica))
    salidas_largo = salida_generica
    salidas_corto = salida_generica

    entradas_largo = entradas_largo.reindex(idx, fill_value=False)
    entradas_corto = entradas_corto.reindex(idx, fill_value=False)
    salidas_largo = salidas_largo.reindex(idx, fill_value=False)
    salidas_corto = salidas_corto.reindex(idx, fill_value=False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto