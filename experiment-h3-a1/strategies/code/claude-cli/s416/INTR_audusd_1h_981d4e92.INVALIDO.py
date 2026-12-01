import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_objetivo": (0, 12, "int"),
    "dias_lookback": (10, 60, "int"),
    "umbral_sigma": (0.0, 1.0, "float"),
    "barras_hold": (1, 5, "int"),
}


def indicators(df, hora_objetivo, dias_lookback, umbral_sigma, barras_hold):
    hora = df.index.hour
    es_hora = (hora == hora_objetivo)

    ret = df["close"].pct_change()

    # Serie de retornos solo en la hora objetivo, NaN en el resto
    ret_hora = ret.where(es_hora)

    # Media y desviación de los retornos de esa hora en las ultimas
    # `dias_lookback` ocurrencias de esa hora (equivalente a dias habiles
    # porque la hora se repite una vez por dia), usando solo barras
    # estrictamente anteriores a la actual (shift(1)) para no mirar el
    # futuro ni usar la barra en curso.
    ret_hora_shift = ret_hora.shift(1)
    m_h = ret_hora_shift.rolling(window=dias_lookback, min_periods=dias_lookback).mean()
    s_h = ret_hora_shift.rolling(window=dias_lookback, min_periods=dias_lookback).std()

    # Propagar hacia adelante para que en la barra de la hora objetivo
    # tengamos el ultimo valor calculado (que ya excluye la barra actual
    # por el shift anterior)
    m_h = m_h.ffill()
    s_h = s_h.ffill()

    out = pd.DataFrame(index=df.index)
    out["hora"] = hora
    out["es_hora_objetivo"] = es_hora
    out["retorno_hora"] = ret_hora
    out["media_retorno_hora"] = m_h
    out["desviacion_retorno_hora"] = s_h
    out["umbral"] = -umbral_sigma * s_h
    return out


def generate_signals(df, hora_objetivo, dias_lookback, umbral_sigma, barras_hold):
    ind = indicators(df, hora_objetivo, dias_lookback, umbral_sigma, barras_hold)

    condicion_hora = ind["es_hora_objetivo"]
    debilidad = ind["media_retorno_hora"] < ind["umbral"]
    datos_validos = ind["media_retorno_hora"].notna() & ind["desviacion_retorno_hora"].notna()

    entries = condicion_hora & debilidad & datos_validos
    entries = entries.fillna(False).astype(bool)

    n = len(df)
    idx_entries = np.flatnonzero(entries.to_numpy())
    exit_arr = np.zeros(n, dtype=bool)
    for i in idx_entries:
        j = i + barras_hold
        if j < n:
            exit_arr[j] = True

    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits