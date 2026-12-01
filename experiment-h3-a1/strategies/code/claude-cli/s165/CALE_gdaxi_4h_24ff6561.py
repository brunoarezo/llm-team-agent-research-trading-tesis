import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (6, 11, "int"),
    "umbral_semana": (-0.03, 0.03, "float"),
    "n_tendencia": (60, 200, "int"),
    "hold_bars": (2, 8, "int"),
    "objetivo": (0.004, 0.020, "float"),
}


def _weekly_prev_return(df):
    """
    Retorno de la semana previa completa, calculado únicamente con barras ya
    cerradas hasta el instante t (sin usar información futura).

    Se marca cada barra con su año-semana ISO. Para cada barra se busca el
    close de la última barra observada de la semana ISO anterior a la suya,
    y se compara con el close de la última barra observada de la semana ISO
    anterior a esa. El resultado se propaga hacia adelante (ffill) dentro de
    la semana corriente, de modo que en el momento de evaluar la barra t solo
    se usan cierres de semanas ya finalizadas antes de t.
    """
    iso = df.index.isocalendar()
    year_week = iso["year"].astype(int) * 100 + iso["week"].astype(int)

    # último close observado por cada semana (año-semana), en orden temporal
    last_close_por_semana = df["close"].groupby(year_week).last()
    semanas_ordenadas = sorted(last_close_por_semana.index.tolist())
    pos = {sem: i for i, sem in enumerate(semanas_ordenadas)}

    r_sem_por_semana = {}
    for sem in semanas_ordenadas:
        i = pos[sem]
        if i >= 2:
            sem_prev = semanas_ordenadas[i - 1]
            sem_prev2 = semanas_ordenadas[i - 2]
            c_prev = last_close_por_semana.loc[sem_prev]
            c_prev2 = last_close_por_semana.loc[sem_prev2]
            r_sem_por_semana[sem] = (c_prev / c_prev2) - 1.0
        else:
            r_sem_por_semana[sem] = np.nan

    r_sem = year_week.map(r_sem_por_semana)
    r_sem = pd.Series(r_sem.values, index=df.index, dtype=float)
    return r_sem


def indicators(df, hora_inicio, umbral_semana, n_tendencia, hold_bars, objetivo):
    close = df["close"]

    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()
    r_semana_previa = _weekly_prev_return(df)

    dow = pd.Series(df.index.dayofweek, index=df.index)  # 0=lunes, 1=martes
    hora = pd.Series(df.index.hour, index=df.index)

    es_dia_objetivo = (dow == 0) | (dow == 1)
    es_hora_sesion = hora >= hora_inicio
    # primera barra de 4h de cada día que cumple la hora de sesión
    grupo_dia = df.index.normalize()
    es_primera_barra_hora_sesion = es_hora_sesion & ~(
        es_hora_sesion.groupby(grupo_dia).cumsum().groupby(grupo_dia).transform("first").eq(0)
    )
    # forma robusta: primera barra del día cuya hora >= hora_inicio
    primera_barra_valida = (
        pd.Series(np.where(es_hora_sesion, hora, np.nan), index=df.index)
        .groupby(grupo_dia)
        .transform(lambda s: s.index == s.first_valid_index() if s.first_valid_index() is not None else False)
    )

    out = pd.DataFrame(index=df.index)
    out["close"] = close
    out["sma_tendencia"] = sma_tendencia
    out["r_semana_previa"] = r_semana_previa
    out["dow"] = dow
    out["hora"] = hora
    out["es_dia_objetivo"] = es_dia_objetivo.astype(float)
    out["primera_barra_sesion"] = primera_barra_valida.astype(float)
    out["distancia_close_sma"] = close - sma_tendencia
    return out


def generate_signals(df, hora_inicio, umbral_semana, n_tendencia, hold_bars, objetivo):
    close = df["close"]
    n = len(df)

    ind = indicators(df, hora_inicio, umbral_semana, n_tendencia, hold_bars, objetivo)

    filtro_dia = ind["es_dia_objetivo"] > 0
    filtro_hora = ind["primera_barra_sesion"] > 0
    filtro_semana = ind["r_semana_previa"] <= umbral_semana
    filtro_tendencia = close > ind["sma_tendencia"]

    condicion_entrada = filtro_dia & filtro_hora & filtro_semana & filtro_tendencia
    condicion_entrada = condicion_entrada.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    entrada_vals = condicion_entrada.to_numpy()

    en_posicion = False
    idx_entrada = -1
    precio_entrada = np.nan

    for i in range(n):
        if not en_posicion:
            if entrada_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                idx_entrada = i
                precio_entrada = close_vals[i]
        else:
            barras_transcurridas = i - idx_entrada
            alcanzo_objetivo = close_vals[i] >= precio_entrada * (1.0 + objetivo)
            alcanzo_horizonte = barras_transcurridas >= hold_bars
            if alcanzo_objetivo or alcanzo_horizonte:
                exits.iloc[i] = True
                en_posicion = False
                idx_entrada = -1
                precio_entrada = np.nan

    return entries, exits