import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (10, 80, "int"),
    "caida_max_pct": (1.0, 15.0, "float"),
    "hold_bars": (1, 6, "int"),
    "hora_sesion": (0, 23, "int"),
}


def indicators(df, sma_n, caida_max_pct, hold_bars, hora_sesion):
    close = df["close"]

    # Filtro de tendencia larga: SMA simple, causal (rolling trailing).
    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    # Retorno de la sesion (dia calendario) completa, usando solo barras propias de cada dia.
    dias = pd.Series(df.index.normalize(), index=df.index)
    open_dia = df["open"].groupby(dias).transform("first")
    close_dia = close.groupby(dias).transform("last")
    ret_dia_bruto = close_dia / open_dia - 1.0

    # Un valor unico por dia, desplazado UN dia hacia adelante en el tiempo (shift positivo = pasado):
    # el valor asignado al dia D es el retorno del dia D-1, que ya esta completo y ocurrido.
    ret_dia_unico = ret_dia_bruto.groupby(dias).first()
    ret_dia_anterior_unico = ret_dia_unico.shift(1)
    ret_dia_anterior = dias.map(ret_dia_anterior_unico)

    # Atributo propio de cada barra (su propia hora), sin mirar barras vecinas.
    hora = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["ret_dia_anterior"] = ret_dia_anterior
    out["hora"] = hora
    return out


def generate_signals(df, sma_n, caida_max_pct, hold_bars, hora_sesion):
    ind = indicators(df, sma_n, caida_max_pct, hold_bars, hora_sesion)
    close = df["close"]

    # Tendencia larga alcista: cierre por encima de la SMA.
    cond_tendencia = close > ind["sma"]

    # No liquidacion forzada: el dia previo completo no cayo mas de caida_max_pct%.
    cond_no_liquidacion = ind["ret_dia_anterior"] >= -(caida_max_pct / 100.0)

    # Barra de cierre de la sesion regular: atributo propio de la barra actual (sin shift negativo).
    cond_barra_cierre_sesion = ind["hora"] == hora_sesion

    entries = (cond_tendencia & cond_no_liquidacion & cond_barra_cierre_sesion).fillna(False)
    entries = entries.astype(bool)

    # Salida mecanica: hold_bars barras despues de la entrada (shift positivo = hacia el futuro, causal).
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits