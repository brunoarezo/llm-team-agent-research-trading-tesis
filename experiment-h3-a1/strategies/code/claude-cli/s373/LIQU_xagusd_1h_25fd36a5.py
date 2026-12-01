import pandas as pd
import numpy as np

PARAM_SPACE = {
    "cierre_pct": (0.05, 0.30, "float"),
    "rango_mult": (1.2, 2.5, "float"),
    "vent_rango": (20, 80, "int"),
    "hold_bars": (2, 10, "int"),
    "stop_mult": (0.5, 2.0, "float"),
}


def indicators(df, cierre_pct, rango_mult, vent_rango, hold_bars, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rango = high - low
    rango_seguro = rango.replace(0, np.nan)

    pos_cierre = (close - low) / rango_seguro

    mediana_rango_prev = rango.shift(1).rolling(window=vent_rango, min_periods=vent_rango).median()

    rango_expandido = rango > (rango_mult * mediana_rango_prev)

    retorno_negativo = close < open_

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["pos_cierre"] = pos_cierre
    out["mediana_rango_prev"] = mediana_rango_prev
    out["rango_expandido"] = rango_expandido.astype(float)
    out["retorno_negativo"] = retorno_negativo.astype(float)
    out["senal_cruda"] = (
        (pos_cierre < cierre_pct) & rango_expandido & retorno_negativo
    ).astype(float)

    return out


def generate_signals(df, cierre_pct, rango_mult, vent_rango, hold_bars, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    n = len(df)

    ind = indicators(df, cierre_pct, rango_mult, vent_rango, hold_bars, stop_mult)
    senal = ind["senal_cruda"].fillna(0).astype(bool)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    pos_abierta = False
    idx_entrada = None
    high_barra_senal = None
    low_barra_senal = None
    stop_nivel = None

    for i in range(n):
        if not pos_abierta:
            # Comprobar si la barra anterior emitió señal -> entrar en apertura actual
            if i > 0 and senal.iloc[i - 1]:
                entries.iloc[i] = True
                pos_abierta = True
                idx_entrada = i
                high_barra_senal = high.iloc[i - 1]
                low_barra_senal = low.iloc[i - 1]
                rango_senal = high_barra_senal - low_barra_senal
                stop_nivel = low_barra_senal - stop_mult * rango_senal
        else:
            barras_transcurridas = i - idx_entrada
            salir = False

            # Objetivo de reposición: precio supera el máximo de la barra señal
            if high.iloc[i] > high_barra_senal:
                salir = True

            # Stop: cae por debajo del nivel de stop
            if low.iloc[i] < stop_nivel:
                salir = True

            # Salida por tiempo
            if barras_transcurridas >= hold_bars:
                salir = True

            if salir:
                exits.iloc[i] = True
                pos_abierta = False
                idx_entrada = None
                high_barra_senal = None
                low_barra_senal = None
                stop_nivel = None

    return entries, exits