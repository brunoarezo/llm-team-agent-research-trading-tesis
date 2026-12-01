import pandas as pd

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "umbral_panico": (0.5, 4.0, "float"),
    "filtro_pos": (0.0, 1.0, "float"),
    "hold_bars": (1, 8, "int"),
}


def _dia_de_la_barra(df):
    # Clave de día derivada únicamente de la marca temporal de la propia
    # barra (nunca de barras futuras).
    idx = df.index
    if isinstance(idx, pd.DatetimeIndex):
        dia = idx.normalize()
    else:
        dia = pd.to_datetime(idx).normalize()
    return pd.Series(dia, index=df.index)


def _componentes_causales(df, atr_n):
    dias = _dia_de_la_barra(df)

    # Primera barra del día: se detecta comparando con la barra ANTERIOR
    # (shift hacia atrás), nunca con la siguiente. Es 100% causal: en el
    # instante en que cierra esta barra ya sabemos si su fecha difiere de
    # la de la barra previa.
    dia_nuevo = dias.ne(dias.shift(1))
    if len(dia_nuevo) > 0:
        dia_nuevo.iloc[0] = False  # no hay día previo completo aún

    # Máximo/mínimo intradía EXPANDIDO (solo usa la barra actual y las
    # anteriores del mismo día): es causal en cada fila, a diferencia de
    # un max()/min() de todo el día.
    high_corrido = df["high"].groupby(dias).cummax()
    low_corrido = df["low"].groupby(dias).cummin()
    rango_corrido = high_corrido - low_corrido

    # Primer cierre del día: la primera barra siempre es anterior (o igual)
    # a la barra actual del mismo día, así que también es causal.
    primer_cierre = df["close"].groupby(dias).transform("first")

    # Al llegar a la última barra de un día, el valor "corrido" coincide
    # exactamente con el valor final de ese día. Un shift(1) hacia atrás,
    # evaluado en la primera barra del día siguiente, recupera ese valor
    # ya cerrado sin mirar nunca hacia adelante.
    high_dia_prev = high_corrido.shift(1)
    low_dia_prev = low_corrido.shift(1)
    rango_dia_prev = rango_corrido.shift(1)
    primer_cierre_dia_prev = primer_cierre.shift(1)
    ultimo_cierre_dia_prev = df["close"].shift(1)

    # Estos valores solo son válidos (recién confirmados) en la barra que
    # abre un día nuevo; se mantienen fijos el resto del día mediante
    # ffill (solo usa el pasado, nunca datos futuros).
    rango_prev_serie = rango_dia_prev.where(dia_nuevo).ffill()
    high_prev_serie = high_dia_prev.where(dia_nuevo).ffill()
    low_prev_serie = low_dia_prev.where(dia_nuevo).ffill()
    retorno_dia_prev = (ultimo_cierre_dia_prev - primer_cierre_dia_prev).where(dia_nuevo).ffill()
    pos_en_dia_prev = (ultimo_cierre_dia_prev - low_dia_prev).where(dia_nuevo).ffill()

    # ATR diario equivalente: media móvil (hacia atrás) del rango de los
    # últimos atr_n días ya cerrados. Se calcula sobre la subserie muestreada
    # una vez por día (las filas "día nuevo"), por lo que el rolling nunca
    # toca barras futuras dentro del propio día.
    rango_en_dia_nuevo = rango_dia_prev.where(dia_nuevo).dropna()
    atr_en_dia_nuevo = rango_en_dia_nuevo.rolling(atr_n, min_periods=atr_n).mean()
    atr_diario = atr_en_dia_nuevo.reindex(df.index).ffill()

    return {
        "dia_nuevo": dia_nuevo,
        "high_corrido": high_corrido,
        "low_corrido": low_corrido,
        "high_prev_dia": high_prev_serie,
        "low_prev_dia": low_prev_serie,
        "rango_prev_dia": rango_prev_serie,
        "retorno_prev_dia": retorno_dia_prev,
        "pos_prev_dia": pos_en_dia_prev,
        "atr_diario": atr_diario,
    }


def indicators(df, atr_n, umbral_panico, filtro_pos, hold_bars):
    c = _componentes_causales(df, atr_n)

    out = pd.DataFrame(index=df.index)
    out["high_corrido"] = c["high_corrido"]
    out["low_corrido"] = c["low_corrido"]
    out["high_prev_dia"] = c["high_prev_dia"]
    out["low_prev_dia"] = c["low_prev_dia"]
    out["rango_prev_dia"] = c["rango_prev_dia"]
    out["retorno_prev_dia"] = c["retorno_prev_dia"]
    out["pos_prev_dia"] = c["pos_prev_dia"]
    out["atr_diario"] = c["atr_diario"]
    out["dia_nuevo"] = c["dia_nuevo"].astype(float)
    return out


def generate_signals(df, atr_n, umbral_panico, filtro_pos, hold_bars):
    c = _componentes_causales(df, atr_n)

    dia_nuevo = c["dia_nuevo"]
    atr_diario = c["atr_diario"]
    retorno_prev_dia = c["retorno_prev_dia"]
    pos_prev_dia = c["pos_prev_dia"]
    rango_prev_dia = c["rango_prev_dia"]

    valido = (
        dia_nuevo
        & atr_diario.notna()
        & retorno_prev_dia.notna()
        & pos_prev_dia.notna()
        & rango_prev_dia.notna()
    )

    filtro_panico = retorno_prev_dia >= (-umbral_panico * atr_diario)
    filtro_posicion = pos_prev_dia >= (filtro_pos * rango_prev_dia)

    entradas = (valido & filtro_panico & filtro_posicion).fillna(False).astype(bool)

    # Salida puramente temporal: hold_bars barras después de la entrada.
    # Es un desplazamiento mecánico de la propia señal, no usa ningún
    # precio futuro para decidir el cierre.
    salidas = entradas.shift(hold_bars, fill_value=False).astype(bool)

    return entradas, salidas