import pandas as pd
import numpy as np

PARAM_SPACE = {
    "cierre_debil_pct": (0.10, 0.60, "float"),
    "vol_mult": (0.3, 2.0, "float"),
    "vol_lookback": (5, 60, "int"),
    "ret_thresh": (0.0, 0.01, "float"),
}


def _dia_y_hora(df):
    # Metadatos de calendario (fecha/hora del índice), conocidos de antemano,
    # no son precios futuros. No se usa shift(-n) en ningún momento.
    fecha = pd.Series(df.index.date, index=df.index)
    hora = pd.Series(df.index.hour, index=df.index)
    return fecha, hora


def indicators(df, cierre_debil_pct, vol_mult, vol_lookback, ret_thresh):
    fecha, hora = _dia_y_hora(df)

    # Máxima hora observada ese día calendario -> bandera "última barra del día".
    # Es una propiedad de la grilla horaria (conocida), no del precio futuro.
    hora_max_dia = hora.groupby(fecha).transform("max")
    es_ultima_barra = (hora == hora_max_dia)

    # High/low del día formados SOLO con barras ya cerradas (acumulado causal).
    day_high = df["high"].groupby(fecha).cummax()
    day_low = df["low"].groupby(fecha).cummin()
    rango_dia = day_high - day_low

    # Retorno de la barra actual.
    ret_barra = (df["close"] - df["open"]) / df["open"].replace(0, np.nan)

    # Posicion del cierre dentro del rango del dia ya formado.
    pos_en_rango = (df["close"] - day_low) / rango_dia.replace(0, np.nan)
    pos_en_rango = pos_en_rango.fillna(1.0)  # sin rango -> no se considera "debil"

    # Volumen de la ultima barra de cada dia (NaN en el resto de barras).
    vol_ultima_barra = df["volume"].where(es_ultima_barra)
    serie_diaria = vol_ultima_barra.dropna()  # un valor por dia, en orden cronologico

    # Media movil de N dias de ese volumen de cierre, calculada SOLO con dias
    # anteriores (shift(1) sobre la serie diaria, es decir, un rezago temporal
    # hacia el pasado, nunca hacia el futuro).
    vol_ma_diaria = serie_diaria.rolling(window=vol_lookback, min_periods=1).mean().shift(1)

    # Se propaga (forward-fill) a todas las barras del dia siguiente, porque ese
    # promedio ya es conocido antes de que empiece el dia en curso.
    vol_ma_full = vol_ma_diaria.reindex(df.index, method="ffill")

    out = pd.DataFrame(index=df.index)
    out["ret_barra"] = ret_barra
    out["pos_en_rango"] = pos_en_rango
    out["day_high"] = day_high
    out["day_low"] = day_low
    out["vol_ma_cierre"] = vol_ma_full
    out["es_ultima_barra"] = es_ultima_barra.astype(float)
    out["volume"] = df["volume"]
    return out


def generate_signals(df, cierre_debil_pct, vol_mult, vol_lookback, ret_thresh):
    ind = indicators(df, cierre_debil_pct, vol_mult, vol_lookback, ret_thresh)

    es_ultima_barra = ind["es_ultima_barra"] >= 0.5
    ret_neg = ind["ret_barra"] < -ret_thresh
    cierre_debil = ind["pos_en_rango"] < cierre_debil_pct

    vol_cond = ind["volume"] > (vol_mult * ind["vol_ma_cierre"])
    vol_cond = vol_cond.fillna(False)

    ret_neg = ret_neg.fillna(False)
    cierre_debil = cierre_debil.fillna(False)

    entries = es_ultima_barra & ret_neg & cierre_debil & vol_cond
    entries = entries.fillna(False).astype(bool)

    # Salida en la barra siguiente (cruza el hueco overnight), hold de 1 barra.
    exits = entries.shift(1).fillna(False).astype(bool)

    return entries, exits