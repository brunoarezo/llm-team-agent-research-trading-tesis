import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_semana": (0, 4, "int"),
    "ultimos_n": (2, 10, "int"),
    "hold_bars": (2, 12, "int"),
    "usar_stop_minimo": (0, 1, "int"),
}


def _bars_por_dia(df):
    # Detecta cuántas barras de 4h componen un día calendario según el índice.
    dias = df.index.normalize()
    conteo = dias.to_series().groupby(dias).transform("count")
    return conteo.astype(int)


def indicators(df, dia_semana, ultimos_n, hold_bars, usar_stop_minimo):
    close = df["close"]
    low = df["low"]

    dias = df.index.normalize()
    dow = df.index.dayofweek

    # Retorno diario cerrado: close del último tramo de 4h de cada día vs el día anterior.
    dias_serie = pd.Series(dias, index=df.index)
    es_ultima_barra_dia = dias_serie.ne(dias_serie.shift(-1))
    # Nota: no usamos shift(-1) para señal, solo para reconstruir el cierre diario
    # a partir de información ya observada hasta ese punto no es directo sin mirar
    # adelante; en su lugar usamos el ultimo close conocido de cada dia via groupby transform.
    ultimo_close_dia = close.groupby(dias).transform("last")
    cierre_diario = ultimo_close_dia.groupby(dias).transform("first")
    # cierre_diario ahora es constante dentro del día y es el close final de ESE día.
    # Solo es seguro usarlo en barras donde ya se conoce (es decir, no en la barra que lo genera
    # antes de completarse); para evitar look-ahead usamos el cierre diario del día ANTERIOR,
    # que para cualquier barra de hoy ya está completamente cerrado.
    cierre_diario_por_dia = cierre_diario.groupby(dias).first()
    cierre_diario_prev = cierre_diario_por_dia.shift(1)
    cierre_diario_prev_barra = dias.map(cierre_diario_prev)

    minimo_diario_por_dia = low.groupby(dias).min()
    minimo_diario_prev = minimo_diario_por_dia.shift(1)
    minimo_dia_previo = dias.map(minimo_diario_prev)

    ret_diario_por_dia = cierre_diario_por_dia.pct_change()
    ret_acum_n_por_dia = ret_diario_por_dia.rolling(ultimos_n).sum().shift(1)
    ret_acum_n = dias.map(ret_acum_n_por_dia)

    primera_barra_dia = dias_serie.ne(dias_serie.shift(1))

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["cierre_diario_prev"] = cierre_diario_prev_barra
    out["minimo_dia_previo"] = minimo_dia_previo
    out["ret_acum_n"] = ret_acum_n
    out["primera_barra_dia"] = primera_barra_dia.astype(int)
    out["bar_en_dia"] = df.groupby(dias).cumcount()
    return out


def generate_signals(df, dia_semana, ultimos_n, hold_bars, usar_stop_minimo):
    ind = indicators(df, dia_semana, ultimos_n, hold_bars, usar_stop_minimo)

    es_dia_objetivo = ind["dow"] == dia_semana
    es_primera_barra = ind["primera_barra_dia"] == 1
    condicion_momentum = ind["ret_acum_n"] < 0

    entries = (
        es_dia_objetivo
        & es_primera_barra
        & condicion_momentum
        & ind["ret_acum_n"].notna()
    )
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    min_dia_prev = ind["minimo_dia_previo"].to_numpy()

    for i in entry_idx:
        limite_tiempo = min(i + hold_bars, n - 1)
        salida_idx = limite_tiempo

        if usar_stop_minimo == 1:
            for j in range(i + 1, limite_tiempo + 1):
                umbral = min_dia_prev[j]
                if not np.isnan(umbral) and low[j] < umbral:
                    salida_idx = j
                    break

        exits.iloc[salida_idx] = True

    return entries, exits