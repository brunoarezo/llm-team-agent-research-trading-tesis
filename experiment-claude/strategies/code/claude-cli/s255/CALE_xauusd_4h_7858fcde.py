import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 1, "int"),        # 0 = lunes, 1 = martes (día objetivo de entrada)
    "lookback_dias": (3, 10, "int"),     # ventana de días para medir el retorno previo
    "umbral_ret": (-0.05, 0.05, "float"),# umbral del retorno de la semana anterior
    "hold_bars": (1, 12, "int"),         # barras de 4h a mantener la posición
}


def indicators(df, dia_entrada, lookback_dias, umbral_ret, hold_bars):
    """
    Expone los valores continuos usados para construir las señales:
      - retorno_look: retorno de los últimos `lookback_dias` días, medido
        exclusivamente con cierres diarios YA cerrados (día anterior al de
        la barra actual hacia atrás). No usa el día en curso.
      - dia_semana: día de la semana de cada barra (0=lunes ... 6=domingo).
    """
    fecha = pd.Series(df.index.normalize(), index=df.index)

    # Cierre diario (último close observado dentro de cada día calendario)
    cierre_diario = df["close"].groupby(fecha).last()

    # Cierre del último día completado ANTES del día de cada barra: para el
    # día D usamos el cierre del día D-1, nunca el propio día D en curso.
    cierre_dia_previo = cierre_diario.shift(1)

    # Retorno de los últimos `lookback_dias` días, medido enteramente con
    # información ya cerrada al momento de abrir la barra actual.
    retorno_diario = cierre_dia_previo.pct_change(lookback_dias)

    # Se traslada (broadcast) el valor diario a cada barra de 4h de ese día.
    retorno_look = fecha.map(retorno_diario)
    retorno_look.name = "retorno_look"

    dia_semana = pd.Series(df.index.dayofweek, index=df.index, name="dia_semana")

    out = pd.DataFrame({
        "retorno_look": retorno_look,
        "dia_semana": dia_semana,
    })
    return out


def generate_signals(df, dia_entrada, lookback_dias, umbral_ret, hold_bars):
    ind = indicators(df, dia_entrada, lookback_dias, umbral_ret, hold_bars)
    retorno_look = ind["retorno_look"]
    dia_semana = ind["dia_semana"]

    fecha = pd.Series(df.index.normalize(), index=df.index)

    # Primera barra de 4h de cada día calendario (compara solo contra la
    # barra anterior, nunca hacia adelante).
    es_primera_barra = fecha.ne(fecha.shift(1))
    es_primera_barra.iloc[0] = True

    entradas = (
        es_primera_barra
        & (dia_semana == dia_entrada)
        & (retorno_look < umbral_ret)
    )
    entradas = entradas.fillna(False)

    n = len(df)
    posiciones = np.arange(n)

    # Última posición de entrada conocida hasta la barra actual (forward
    # fill causal: solo usa entradas pasadas o la actual, nunca futuras).
    marca_pos_entrada = pd.Series(
        np.where(entradas.values, posiciones, np.nan), index=df.index
    )
    ultima_pos_entrada = marca_pos_entrada.ffill()
    barras_desde_entrada = posiciones - ultima_pos_entrada.values

    # Fecha de la última entrada conocida hasta la barra actual, también con
    # forward fill causal.
    marca_fecha_entrada = fecha.where(entradas.values)
    ultima_fecha_entrada = marca_fecha_entrada.ffill()

    # Límite de calendario: el "día siguiente" al de entrada debe haberse
    # completado. En vez de intentar detectar la última barra del día
    # siguiente (lo que exigiría mirar hacia adelante), se exige que la
    # fecha de la barra actual haya avanzado hasta el segundo día posterior
    # a la entrada; esto se decide únicamente con la fecha de la propia
    # barra actual y la fecha de la última entrada pasada, sin usar
    # información futura.
    limite_calendario = ultima_fecha_entrada + pd.Timedelta(days=2)

    hay_entrada_previa = ultima_pos_entrada.notna()

    cond_hold = pd.Series(barras_desde_entrada >= hold_bars, index=df.index)
    cond_calendario = fecha >= limite_calendario

    salidas = (cond_hold.fillna(False) | cond_calendario.fillna(False)) & hay_entrada_previa
    salidas = salidas.fillna(False)

    return entradas.astype(bool), salidas.astype(bool)