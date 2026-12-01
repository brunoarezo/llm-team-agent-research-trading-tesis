import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dias_entrada": (0, 3, "int"),
    "vent_retorno": (3, 12, "int"),
    "vent_tendencia": (60, 200, "int"),
    "hold_bars": (3, 9, "int"),
}

# Agrupamientos predefinidos de días de la semana (0=lunes ... 6=domingo).
# Cada uno representa un tramo de menor participación institucional distinto.
_GRUPOS_DIAS = {
    0: {0, 1},          # lunes-martes: resaca del fin de semana
    1: {1, 2},           # martes-miércoles: mitad de semana baja
    2: {2, 3},           # miércoles-jueves
    3: {0, 1, 2, 3},     # lunes a jueves (todo el tramo pre-viernes)
}


def _dias_seleccionados(dias_entrada):
    clave = int(round(dias_entrada))
    clave = min(max(clave, 0), 3)
    return _GRUPOS_DIAS[clave]


def indicators(df, dias_entrada, vent_retorno, vent_tendencia, hold_bars):
    close = df["close"]

    # Retorno acumulado de las últimas vent_retorno barras CERRADAS
    # (no incluye la barra actual en el denominador: usamos shift(1)
    # para que el cálculo quede referido a información ya cerrada).
    ret_acumulado = close.shift(1) / close.shift(1 + vent_retorno) - 1.0

    # Desviación típica de los retornos barra-a-barra de la ventana vent_retorno
    ret_barra = close.pct_change()
    std_retorno = ret_barra.rolling(window=vent_retorno, min_periods=vent_retorno).std()

    # Media móvil de tendencia (filtro de régimen)
    sma_tendencia = close.rolling(window=vent_tendencia, min_periods=vent_tendencia).mean()

    # Día de la semana de cada barra y marca de "primera barra del día"
    dow = pd.Series(df.index.dayofweek, index=df.index)
    fecha = pd.Series(df.index.date, index=df.index)
    primera_barra_dia = fecha.ne(fecha.shift(1))
    primera_barra_dia.iloc[0] = True

    out = pd.DataFrame(index=df.index)
    out["ret_acumulado"] = ret_acumulado
    out["std_retorno"] = std_retorno
    out["sma_tendencia"] = sma_tendencia
    out["dow"] = dow
    out["primera_barra_dia"] = primera_barra_dia.astype(float)
    return out


def generate_signals(df, dias_entrada, vent_retorno, vent_tendencia, hold_bars):
    ind = indicators(df, dias_entrada, vent_retorno, vent_tendencia, hold_bars)
    close = df["close"]
    n = len(df)

    dias_validos = _dias_seleccionados(dias_entrada)

    cond_dia = ind["dow"].isin(dias_validos)
    cond_concesion = ind["ret_acumulado"] < 0.0
    cond_regimen = close > ind["sma_tendencia"]
    cond_primera_barra = ind["primera_barra_dia"] > 0.5

    señal_entrada_base = (
        cond_primera_barra & cond_dia & cond_concesion & cond_regimen
    ).fillna(False).to_numpy()

    ret_acumulado = ind["ret_acumulado"].to_numpy()
    std_retorno = ind["std_retorno"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    en_posicion = False
    barra_entrada = -1
    precio_entrada = np.nan

    close_vals = close.to_numpy()

    for i in range(n):
        if not en_posicion:
            if señal_entrada_base[i]:
                entries[i] = True
                en_posicion = True
                barra_entrada = i
                precio_entrada = close_vals[i]
        else:
            barras_transcurridas = i - barra_entrada

            # Salida anticipada: el retorno acumulado desde la entrada
            # (usando solo precios ya conocidos hasta la barra actual)
            # supera la desviación típica reciente de los retornos.
            if precio_entrada != 0 and not np.isnan(precio_entrada):
                ret_desde_entrada = close_vals[i] / precio_entrada - 1.0
            else:
                ret_desde_entrada = 0.0

            umbral_std = std_retorno[i]
            salida_anticipada = (
                not np.isnan(umbral_std)
                and ret_desde_entrada > umbral_std
            )

            salida_por_tiempo = barras_transcurridas >= hold_bars

            if salida_anticipada or salida_por_tiempo:
                exits[i] = True
                en_posicion = False
                barra_entrada = -1
                precio_entrada = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits