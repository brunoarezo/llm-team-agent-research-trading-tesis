import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada_ini": (0, 4, "int"),    # día ISO de inicio de ventana de entrada (0=lunes ... 4=viernes)
    "dia_entrada_fin": (0, 4, "int"),    # día ISO de fin de ventana de entrada
    "hora_entrada": (0, 23, "int"),      # hora del día (hora de la barra) para entrar
    "filtro_bars": (5, 30, "int"),       # nº de días para la media móvil diaria del cierre
    "hold_bars": (1, 24, "int"),         # barras de 1h que se mantiene la posición
}


def _condicion_viernes_causal(df, filtro_bars):
    """
    Calcula, de forma estrictamente causal, si el cierre de la última barra
    del viernes quedó por debajo de su media móvil de `filtro_bars` días.

    El resultado se "congela" el viernes (dato conocido al cierre del viernes)
    y se desplaza UN día de trading hacia adelante antes de quedar disponible,
    de modo que:
      - El lunes siguiente ve el valor calculado con el cierre del viernes.
      - El martes siguiente SIGUE viendo ese mismo valor del viernes (no el
        del lunes), porque se propaga hacia delante (ffill) y solo se
        actualiza con el viernes siguiente.
    Nunca se usa información de una barra posterior a la que se evalúa.
    """
    fechas = pd.Index(df.index.date)
    cierre_diario = pd.Series(df["close"].to_numpy(), index=df.index).groupby(fechas).last()
    cierre_diario.index = pd.to_datetime(cierre_diario.index)
    cierre_diario = cierre_diario.sort_index()

    sma_diaria = cierre_diario.rolling(filtro_bars, min_periods=filtro_bars).mean()

    es_viernes = cierre_diario.index.weekday == 4  # 4 = viernes

    diff_diaria = (cierre_diario - sma_diaria)
    diff_viernes = diff_diaria.where(es_viernes)          # NaN salvo en viernes
    cond_viernes = (cierre_diario < sma_diaria).where(es_viernes)  # NaN salvo en viernes

    # Se propaga el último valor de viernes conocido y se retrasa un día de
    # trading para que no esté disponible el propio viernes, solo a partir
    # de la siguiente sesión (lunes, y se mantiene para el martes, etc.)
    diff_disponible = diff_viernes.ffill().shift(1)
    cond_disponible = cond_viernes.ffill().shift(1)

    return diff_disponible, cond_disponible


def indicators(df, dia_entrada_ini, dia_entrada_fin, hora_entrada, filtro_bars, hold_bars):
    diff_disponible, cond_disponible = _condicion_viernes_causal(df, filtro_bars)

    fechas_bar = pd.to_datetime(pd.Index(df.index.date))
    diff_mapeado = diff_disponible.reindex(fechas_bar).to_numpy()
    cond_mapeado = cond_disponible.reindex(fechas_bar).to_numpy()

    out = pd.DataFrame(index=df.index)
    out["desvio_cierre_viernes_vs_sma"] = diff_mapeado
    out["condicion_viernes_defensivo"] = cond_mapeado  # 1.0 / 0.0 / NaN
    out["weekday"] = df.index.weekday.astype(float)
    out["hour"] = df.index.hour.astype(float)
    return out


def generate_signals(df, dia_entrada_ini, dia_entrada_fin, hora_entrada, filtro_bars, hold_bars):
    ind = indicators(df, dia_entrada_ini, dia_entrada_fin, hora_entrada, filtro_bars, hold_bars)

    condicion = ind["condicion_viernes_defensivo"].fillna(0).astype(bool)

    weekday = df.index.weekday
    hour = df.index.hour

    if dia_entrada_ini <= dia_entrada_fin:
        ventana_dias = (weekday >= dia_entrada_ini) & (weekday <= dia_entrada_fin)
    else:
        ventana_dias = (weekday >= dia_entrada_ini) | (weekday <= dia_entrada_fin)

    ventana_hora = hour == hora_entrada

    entries = pd.Series(condicion.to_numpy() & ventana_dias & ventana_hora, index=df.index)
    entries = entries.fillna(False).astype(bool)

    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits