import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada_1": (0, 4, "int"),       # 0=lunes ... 4=viernes
    "dia_entrada_2": (0, 4, "int"),       # segundo día candidato
    "umbral_debilidad": (-0.02, 0.01, "float"),  # retorno de la sesión de entrada
    "hold_sesiones": (1, 3, "int"),       # sesiones completas en cartera
    "k_stop": (1.0, 6.0, "float"),        # múltiplos del rango medio de 20 sesiones
}


def _estructura_sesiones(df):
    """
    Construye, de forma estrictamente causal, la estructura de sesiones
    (barras horarias -> sesión diaria) necesaria para el resto de cálculos.

    - es_inicio_sesion: True en la primera barra de cada día. Se calcula
      comparando la fecha de la barra con la fecha de la barra ANTERIOR
      (shift(1), hacia atrás), nunca con la siguiente.
    - hora_cierre: la hora fija en la que cierra la sesión. Se obtiene una
      única vez a partir del PRIMER día presente en los datos (un horario de
      mercado es un dato estructural fijo, no una estadística de precio) y
      ese primer día queda excluido de cualquier señal, de modo que para
      todas las sesiones que sí generan señales, "hora_cierre" es una
      constante ya conocida de antemano (proviene de un día estrictamente
      anterior).
    - es_cierre_sesion: True en la barra cuya hora coincide con hora_cierre,
      excluyendo el primer día.
    """
    idx = df.index
    fecha = pd.Series(idx.date, index=idx)
    es_inicio_sesion = fecha.ne(fecha.shift(1))
    es_inicio_sesion.iloc[0] = True

    horas = pd.Series(idx.hour, index=idx)
    primer_dia = fecha.iloc[0]
    es_primer_dia = fecha.eq(primer_dia)
    horas_primer_dia = horas[es_primer_dia]
    hora_cierre = int(horas_primer_dia.max())

    es_cierre_sesion = horas.eq(hora_cierre) & (~es_primer_dia)

    session_id = es_inicio_sesion.cumsum()

    return fecha, es_inicio_sesion, es_cierre_sesion, session_id


def _series_base(df):
    fecha, es_inicio_sesion, es_cierre_sesion, session_id = _estructura_sesiones(df)

    # Máximo/mínimo recorrido DENTRO de la sesión en curso, acumulado barra a
    # barra (cummax/cummin solo usan filas presentes y pasadas del mismo
    # grupo, nunca filas futuras del mismo día).
    running_high = df.groupby(session_id)["high"].cummax()
    running_low = df.groupby(session_id)["low"].cummin()
    rango_sesion_actual = running_high - running_low

    # Cierre de la sesión anterior ya completada: se marca el close solo en
    # las barras de cierre, se propaga hacia adelante (ffill, solo pasado) y
    # se desplaza una barra (shift(1), solo pasado) para excluir el cierre de
    # la propia barra de cierre actual.
    close_en_cierre = df["close"].where(es_cierre_sesion)
    cierre_sesion_prev = close_en_cierre.ffill().shift(1)

    retorno_sesion = df["close"] / cierre_sesion_prev - 1.0

    # Rango medio de las últimas 20 sesiones COMPLETADAS, excluyendo la que
    # acaba de cerrar en la barra actual (shift(1) sobre la subserie de
    # cierres, que está ordenada en el tiempo => solo usa sesiones previas).
    idx_cierre = df.index[es_cierre_sesion]
    rangos_cierre = rango_sesion_actual.loc[idx_cierre]
    media20_cierre = rangos_cierre.rolling(20, min_periods=5).mean().shift(1)

    rango_medio_20 = pd.Series(np.nan, index=df.index)
    rango_medio_20.loc[idx_cierre] = media20_cierre.values
    rango_medio_20 = rango_medio_20.ffill()

    dia_semana = pd.Series(df.index.dayofweek.astype(float), index=df.index)

    return {
        "es_cierre_sesion": es_cierre_sesion,
        "retorno_sesion": retorno_sesion,
        "cierre_sesion_prev": cierre_sesion_prev,
        "rango_medio_20": rango_medio_20,
        "dia_semana": dia_semana,
    }


def indicators(df, dia_entrada_1, dia_entrada_2, umbral_debilidad, hold_sesiones, k_stop):
    datos = _series_base(df)

    out = pd.DataFrame(index=df.index)
    out["dia_semana"] = datos["dia_semana"]
    out["es_cierre_sesion"] = datos["es_cierre_sesion"].astype(float)
    out["cierre_sesion_prev"] = datos["cierre_sesion_prev"]
    out["retorno_sesion"] = datos["retorno_sesion"]
    out["rango_medio_20"] = datos["rango_medio_20"]
    out["umbral_debilidad"] = float(umbral_debilidad)
    out["dias_entrada_marca"] = datos["dia_semana"].isin(
        [float(dia_entrada_1), float(dia_entrada_2)]
    ).astype(float)
    out["hold_sesiones"] = float(hold_sesiones)
    out["k_stop"] = float(k_stop)
    return out


def generate_signals(df, dia_entrada_1, dia_entrada_2, umbral_debilidad, hold_sesiones, k_stop):
    datos = _series_base(df)
    es_cierre_sesion = datos["es_cierre_sesion"].to_numpy()
    retorno_sesion = datos["retorno_sesion"].to_numpy()
    rango_medio_20 = datos["rango_medio_20"].to_numpy()
    dia_semana = datos["dia_semana"].to_numpy()
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()

    dias_validos = {float(dia_entrada_1), float(dia_entrada_2)}
    hold_sesiones = int(hold_sesiones)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    sesiones_en_curso = 0
    precio_stop = -np.inf

    for i in range(n):
        if en_posicion:
            if low[i] <= precio_stop:
                exits[i] = True
                en_posicion = False
            elif es_cierre_sesion[i]:
                sesiones_en_curso += 1
                if sesiones_en_curso >= hold_sesiones:
                    exits[i] = True
                    en_posicion = False

        if (not en_posicion) and es_cierre_sesion[i]:
            r = retorno_sesion[i]
            if (
                (not np.isnan(r))
                and dia_semana[i] in dias_validos
                and r < umbral_debilidad
            ):
                entries[i] = True
                en_posicion = True
                sesiones_en_curso = 0
                rango_ref = rango_medio_20[i]
                if np.isnan(rango_ref):
                    precio_stop = -np.inf
                else:
                    precio_stop = close[i] - k_stop * rango_ref

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits