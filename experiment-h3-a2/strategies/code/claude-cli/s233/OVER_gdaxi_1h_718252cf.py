import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_rango": (0.1, 0.9, "float"),
    "caida_max": (0.01, 0.10, "float"),
    "hold_bars": (1, 12, "int"),
    "take_pct": (0.002, 0.05, "float"),
}


def _prev_day_stats(df):
    """
    Calcula, para cada barra, los agregados (open/high/low/close) del ULTIMO
    dia de negociacion COMPLETO anterior al dia en curso.

    Clave anti-lookahead: no se intenta detectar "la ultima barra del dia
    actual" (eso exigiria conocer si existe una barra futura con distinta
    fecha, lo cual es informacion futura). En su lugar se detecta, de forma
    causal, el primer bar de cada nuevo dia (comparando con el dia de la
    barra ANTERIOR via shift(1), que es informacion pasada) y se le asocian
    los agregados del dia previo, que ya esta cerrado por completo en ese
    momento. Los agregados diarios se calculan con groupby+agg (no con
    transform sobre el propio dia, que si usaria barras futuras del mismo
    dia) y luego se desplazan un dia hacia adelante con shift(1) a nivel
    diario, es decir, usando solo dias ya finalizados.
    """
    date = pd.Series(df.index.normalize(), index=df.index)
    prev_date = date.shift(1)
    nuevo_dia = (date != prev_date) & prev_date.notna()
    # el primer bar del dataset tambien es "nuevo dia" pero no tiene dia
    # previo: se marca aparte para que sus indicadores queden en NaN.
    nuevo_dia = nuevo_dia | (prev_date.isna())

    daily = df.groupby(date).agg(
        day_open=("open", "first"),
        day_high=("high", "max"),
        day_low=("low", "min"),
        day_close=("close", "last"),
    ).sort_index()

    # shift a nivel DIARIO: para la fecha D, contiene los datos de D-1,
    # dia ya cerrado -> no es informacion futura respecto de ninguna barra
    # de la fecha D.
    prev_daily = daily.shift(1)

    prev_open = date.map(prev_daily["day_open"])
    prev_high = date.map(prev_daily["day_high"])
    prev_low = date.map(prev_daily["day_low"])
    prev_close = date.map(prev_daily["day_close"])

    rango = (prev_high - prev_low).replace(0.0, np.nan)
    pos_en_rango = (prev_close - prev_low) / rango
    retorno_dia_anterior = (prev_close - prev_open) / prev_open.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "nuevo_dia": nuevo_dia.astype(bool),
            "prev_open": prev_open,
            "prev_high": prev_high,
            "prev_low": prev_low,
            "prev_close": prev_close,
            "rango_dia_anterior": rango,
            "pos_en_rango_dia_anterior": pos_en_rango,
            "retorno_dia_anterior": retorno_dia_anterior,
        },
        index=df.index,
    )
    return out


def indicators(df, umbral_rango, caida_max, hold_bars, take_pct):
    ind = _prev_day_stats(df)

    umbral_precio = ind["prev_low"] + umbral_rango * ind["rango_dia_anterior"]
    ind["umbral_precio_cierre_firme"] = umbral_precio
    ind["caida_max_umbral"] = -caida_max

    return ind[
        [
            "prev_open",
            "prev_high",
            "prev_low",
            "prev_close",
            "rango_dia_anterior",
            "pos_en_rango_dia_anterior",
            "retorno_dia_anterior",
            "umbral_precio_cierre_firme",
            "caida_max_umbral",
        ]
    ]


def generate_signals(df, umbral_rango, caida_max, hold_bars, take_pct):
    ind = _prev_day_stats(df)
    close = df["close"]

    cierre_firme = ind["prev_close"] > (
        ind["prev_low"] + umbral_rango * ind["rango_dia_anterior"]
    )
    sin_panico = ind["retorno_dia_anterior"] >= -caida_max

    entry_cond = ind["nuevo_dia"] & cierre_firme & sin_panico
    entries = entry_cond.fillna(False)

    # Conteo de barras desde la ultima entrada y precio de entrada,
    # calculados de forma puramente causal (cumsum/cumcount/transform
    # 'first' solo miran hacia atras dentro de cada bloque ya iniciado).
    entry_id = entries.cumsum()
    barras_desde_entrada = entry_id.groupby(entry_id).cumcount()
    entry_price = close.groupby(entry_id).transform("first")

    ret_acum = (close - entry_price) / entry_price

    exit_cond = (
        (entry_id > 0)
        & (barras_desde_entrada >= 1)
        & ((barras_desde_entrada >= hold_bars) | (ret_acum >= take_pct))
    )
    exits = exit_cond.fillna(False)

    return entries, exits