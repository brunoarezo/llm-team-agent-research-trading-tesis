import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_pct": (0.5, 1.2, "float"),
    "n_rango": (10, 60, "int"),
    "horas_sesion": (5, 9, "int"),
}


def _session_true_range_pct(df, horas_sesion):
    """
    Calcula, para cada barra horaria, el rango verdadero de la jornada
    (max-min)/close acumulado desde el inicio de la sesion (bloque de
    'horas_sesion' barras) hasta esa barra, usando solo datos ya conocidos
    en ese instante (sin mirar el resto de la jornada).
    """
    n = len(df)
    pos_en_sesion = np.arange(n) % horas_sesion
    grupo_sesion = np.arange(n) // horas_sesion

    high = df["high"].values
    low = df["low"].values
    close = df["close"].values

    rango_pct = np.full(n, np.nan)
    max_acum = -np.inf
    min_acum = np.inf
    grupo_actual = -1

    for i in range(n):
        if grupo_sesion[i] != grupo_actual:
            grupo_actual = grupo_sesion[i]
            max_acum = high[i]
            min_acum = low[i]
        else:
            if high[i] > max_acum:
                max_acum = high[i]
            if low[i] < min_acum:
                min_acum = low[i]
        if close[i] != 0:
            rango_pct[i] = (max_acum - min_acum) / close[i]
        else:
            rango_pct[i] = np.nan

    return pd.Series(rango_pct, index=df.index), pd.Series(pos_en_sesion, index=df.index)


def indicators(df, rango_pct, n_rango, horas_sesion):
    session_range_pct, pos_en_sesion = _session_true_range_pct(df, horas_sesion)

    # Rango final de cada jornada: el valor acumulado en la ultima barra
    # de cada bloque de sesion (pos_en_sesion == horas_sesion - 1).
    es_cierre_sesion = (pos_en_sesion == (horas_sesion - 1))
    rango_dia_cerrado = session_range_pct.where(es_cierre_sesion)
    # Propagar hacia adelante el ultimo rango de jornada completa conocido
    # (dato ya cerrado y materializado, nunca el de la jornada en curso).
    rango_dia_cerrado = rango_dia_cerrado.ffill()
    # Excluir el propio dia de cierre de su mediana: usamos el valor
    # desplazado una posicion para que la mediana de referencia solo
    # contenga jornadas anteriores a la actual.
    rango_dia_prev = rango_dia_cerrado.shift(1)

    mediana_rango = rango_dia_prev.rolling(window=n_rango, min_periods=n_rango).median()

    ratio_rango = rango_dia_prev / mediana_rango

    out = pd.DataFrame(index=df.index)
    out["pos_en_sesion"] = pos_en_sesion
    out["es_cierre_sesion"] = es_cierre_sesion
    out["rango_dia_prev_pct"] = rango_dia_prev
    out["mediana_rango"] = mediana_rango
    out["ratio_rango"] = ratio_rango
    return out


def generate_signals(df, rango_pct, n_rango, horas_sesion):
    ind = indicators(df, rango_pct, n_rango, horas_sesion)

    n = len(df)
    pos_en_sesion = ind["pos_en_sesion"].values
    es_cierre_sesion = ind["es_cierre_sesion"].values
    ratio_rango = ind["ratio_rango"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Entrada: en la barra de cierre de la sesion americana (ya cerrada),
    # si el rango de esa jornada (recien cerrada) fue contenido respecto
    # a la mediana de jornadas previas.
    cond_entrada = es_cierre_sesion & (ratio_rango < rango_pct) & (~np.isnan(ratio_rango))
    entries[cond_entrada] = True

    # Salida: en la primera barra de la reapertura siguiente, es decir,
    # una barra despues de cada entrada (pos_en_sesion == 0 de la sesion
    # siguiente coincide exactamente con indice+1 dado el bloque fijo de
    # 'horas_sesion' barras).
    idx_entradas = np.where(cond_entrada)[0]
    idx_salidas = idx_entradas + 1
    idx_salidas = idx_salidas[idx_salidas < n]
    exits[idx_salidas] = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits