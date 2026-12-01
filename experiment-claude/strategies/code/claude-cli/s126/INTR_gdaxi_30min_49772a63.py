import pandas as pd
import numpy as np

PARAM_SPACE = {
    "or_barras": (2, 8, "int"),
    "rango_n": (5, 40, "int"),
    "rango_mult": (0.5, 2.5, "float"),
    "hora_cierre_sesion": (15, 18, "int"),
}


def indicators(df, or_barras, rango_n, rango_mult, hora_cierre_sesion):
    high = df["high"]
    low = df["low"]

    day = df.index.normalize()
    pos = pd.Series(np.arange(len(df)), index=df.index)
    pos = pos.groupby(day).transform(lambda s: s - s.iloc[0])

    # Rango de apertura: solo con las primeras `or_barras` barras (ya cerradas)
    # de cada día. mask_or_window solo marca barras dentro de esa ventana.
    mask_or_window = pos < or_barras
    or_alto_dia = high.where(mask_or_window).groupby(day).transform("max")
    or_bajo_dia = low.where(mask_or_window).groupby(day).transform("min")

    # El valor solo se revela a partir de la barra siguiente a la ventana de
    # apertura (pos >= or_barras): en ese instante todas las barras que
    # formaron el máx/mín ya cerraron antes que la barra actual, sin usar
    # ninguna barra futura.
    valid_or = pos >= or_barras
    or_alto = or_alto_dia.where(valid_or)
    or_bajo = or_bajo_dia.where(valid_or)
    or_mid = (or_alto + or_bajo) / 2.0

    # Rango medio de las últimas `rango_n` barras, excluyendo la barra actual
    # (shift(1) antes del rolling) para no mezclar el rango de la propia
    # barra de ruptura con el promedio de referencia.
    range_bar = high - low
    avg_range = range_bar.shift(1).rolling(rango_n, min_periods=rango_n).mean()

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "or_alto": or_alto,
            "or_bajo": or_bajo,
            "or_mid": or_mid,
            "range_bar": range_bar,
            "avg_range": avg_range,
            "hour": hour,
            "pos": pos,
        },
        index=df.index,
    )
    return out


def generate_signals(df, or_barras, rango_n, rango_mult, hora_cierre_sesion):
    ind = indicators(df, or_barras, rango_n, rango_mult, hora_cierre_sesion)
    close = df["close"]
    day = df.index.normalize()

    # Días de flujo institucional: martes, miércoles, jueves
    # (Monday=0 ... Sunday=6 en pandas.dayofweek)
    dias_activos = df.index.dayofweek.isin([1, 2, 3])
    dias_activos = pd.Series(dias_activos, index=df.index)

    or_lista = ind["or_alto"].notna() & ind["or_bajo"].notna()
    avg_lista = ind["avg_range"].notna()

    ruptura = close > ind["or_alto"]
    confirmacion = ind["range_bar"] > (ind["avg_range"] * rango_mult)

    raw_entry = dias_activos & or_lista & avg_lista & ruptura & confirmacion
    raw_entry = raw_entry.fillna(False)

    # Una sola entrada por día: se conserva solo la primera señal cruda del día,
    # usando cumsum dentro del día (información solo del pasado + presente).
    entry_order = raw_entry.groupby(day).cumsum()
    entries = raw_entry & (entry_order == 1)
    entries = entries.fillna(False)

    # Salida por pérdida del punto medio del rango de apertura...
    perdida_mid = (close < ind["or_mid"]) & ind["or_mid"].notna()
    # ...o cierre forzoso al llegar a la hora de cierre de sesión (solo usa
    # la marca de tiempo de la propia barra, nunca barras futuras).
    cierre_forzoso = ind["hour"] >= hora_cierre_sesion

    exits = (perdida_mid | cierre_forzoso).fillna(False)

    return entries, exits