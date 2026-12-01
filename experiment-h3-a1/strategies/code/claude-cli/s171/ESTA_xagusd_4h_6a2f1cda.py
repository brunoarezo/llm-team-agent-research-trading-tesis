import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_umbral": (-0.03, 0.03, "float"),
    "hold_bars": (1, 6, "int"),
    "bar_viernes": (2, 5, "int"),
}


def _bar_of_day(df):
    """
    Índice de la barra dentro de cada día natural (0 = primera barra del día,
    1 = segunda, ...), contado solo con barras ya vistas (pasado y presente).
    No usa información futura: pandas.groupby(...).cumcount() solo cuenta
    las filas que ya aparecieron dentro de cada grupo, en el orden en que
    llegan (los datos vienen ordenados cronológicamente).
    """
    day_key = pd.Series(df.index.date, index=df.index)
    return day_key.groupby(day_key).cumcount()


def indicators(df, ret_umbral, hold_bars, bar_viernes):
    dow = pd.Series(df.index.dayofweek, index=df.index)  # lunes=0 ... viernes=4
    bar_of_day = _bar_of_day(df)

    es_viernes = dow == 4
    # Barra objetivo del viernes: la bar_viernes-ésima barra de 4h del día,
    # solo si ese día es viernes. bar_of_day se construye únicamente con
    # información pasada/presente (ver _bar_of_day), así que esta bandera
    # es materializable en el momento en que la barra cierra, sin mirar
    # ninguna barra posterior.
    es_barra_objetivo_viernes = es_viernes & (bar_of_day == bar_viernes)

    # Retorno de 1 barra, estrictamente causal (close actual / close anterior).
    ret_1b = df["close"] / df["close"].shift(1) - 1.0

    # Retorno del viernes materializado: solo tiene valor en la barra
    # objetivo del viernes; en el resto de barras queda en NaN (no se usa
    # como señal ahí). No hay shift(-1), ni bfill, ni estadísticos globales:
    # todo depende exclusivamente de close.shift(1), que es pasado.
    ret_viernes = ret_1b.where(es_barra_objetivo_viernes)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow.astype(float)
    out["bar_of_day"] = bar_of_day.astype(float)
    out["es_barra_objetivo_viernes"] = es_barra_objetivo_viernes.astype(float)
    out["ret_1b"] = ret_1b
    out["ret_viernes"] = ret_viernes
    return out


def generate_signals(df, ret_umbral, hold_bars, bar_viernes):
    ind = indicators(df, ret_umbral, hold_bars, bar_viernes)

    es_barra_objetivo_viernes = ind["es_barra_objetivo_viernes"] > 0.5
    ret_viernes = ind["ret_viernes"]

    # Entrada: al cierre de la barra objetivo del viernes, si ese cierre fue
    # débil o plano (retorno por debajo del umbral). Comparación con NaN da
    # False de forma segura fuera de la barra objetivo.
    entries = es_barra_objetivo_viernes & (ret_viernes < ret_umbral)
    entries = entries.fillna(False)

    # Salida puramente de calendario: hold_bars barras después de la
    # entrada. shift(hold_bars) con hold_bars > 0 solo mira hacia atrás
    # (desplaza una señal ya ocurrida hacia el futuro en el tiempo del
    # backtest), nunca hacia adelante.
    exits = entries.shift(hold_bars, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits