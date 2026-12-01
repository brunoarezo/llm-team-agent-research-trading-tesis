import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_cierre": (0.3, 0.9, "float"),
    "atr_mult": (0.5, 3.0, "float"),
    "rango_atr_dias": (5, 30, "int"),
    "hora_entrada": (14, 20, "int"),
    "hora_salida": (6, 10, "int"),
}


def _daily_atr(df, rango_atr_dias):
    daily = df.resample("1D").agg({"high": "max", "low": "min", "close": "last"}).dropna(how="all")
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(rango_atr_dias, min_periods=rango_atr_dias).mean()
    # Solo se usa el ATR ya cerrado de días previos: nunca el del día en curso.
    atr = atr.shift(1)
    return atr


def indicators(df, umbral_cierre, atr_mult, rango_atr_dias, hora_entrada, hora_salida):
    day_key = df.index.floor("D")
    grp = df.groupby(day_key)

    high_dia = grp["high"].cummax()
    low_dia = grp["low"].cummin()
    rango_dia = high_dia - low_dia

    pos_en_rango = (df["close"] - low_dia) / rango_dia.replace(0.0, np.nan)

    atr_daily = _daily_atr(df, rango_atr_dias)
    atr_en_barra = pd.Series(atr_daily.reindex(day_key).values, index=df.index)

    hora = df.index.hour

    out = pd.DataFrame(index=df.index)
    out["high_dia"] = high_dia
    out["low_dia"] = low_dia
    out["rango_dia"] = rango_dia
    out["pos_en_rango"] = pos_en_rango
    out["atr_dias"] = atr_en_barra
    out["rango_vs_atr"] = rango_dia / atr_en_barra
    out["hora"] = hora
    out["es_barra_entrada"] = hora == hora_entrada
    out["es_barra_salida"] = hora == hora_salida
    return out


def generate_signals(df, umbral_cierre, atr_mult, rango_atr_dias, hora_entrada, hora_salida):
    ind = indicators(df, umbral_cierre, atr_mult, rango_atr_dias, hora_entrada, hora_salida)

    filtro_volatilidad = ind["rango_vs_atr"] <= atr_mult

    entries = (
        ind["es_barra_entrada"]
        & (ind["pos_en_rango"] >= umbral_cierre)
        & filtro_volatilidad
        & ind["rango_dia"].gt(0)
        & ind["atr_dias"].notna()
    )

    exits = ind["es_barra_salida"]

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits