import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_apertura": (6, 9, "int"),      # hora UTC de la primera barra de la sesión de Londres
    "hora_cierre": (14, 17, "int"),      # hora UTC de la última barra de la sesión de Londres
    "umbral_desp": (0.3, 2.5, "float"),  # múltiplo de la desv. típica nocturna exigido
    "n_dias": (10, 60, "int"),           # ventana (en nº de aperturas) para la desv. típica nocturna
    "hold_bars": (1, 8, "int"),          # nº máximo de barras en la operación
}


def indicators(df, hora_apertura, hora_cierre, umbral_desp, n_dias, hold_bars):
    close = df["close"]
    hour = pd.Series(df.index.hour, index=df.index)

    es_apertura = hour == hora_apertura
    es_cierre = hour == hora_cierre

    # Cierre de la última barra de la sesión de Londres anterior, propagado
    # hacia adelante solo con información ya conocida (ffill es causal).
    close_sesion_anterior = close.where(es_cierre).ffill()

    # Cierre de la barra inmediatamente anterior a la actual (ya cerrada).
    close_barra_previa = close.shift(1)

    # Retorno acumulado del tramo nocturno, evaluado en cada barra (solo tiene
    # sentido económico en las barras de apertura de Londres).
    retorno_nocturno = np.log(close_barra_previa) - np.log(close_sesion_anterior)

    # Serie de retornos nocturnos solo en las barras de apertura de Londres.
    retorno_nocturno_apertura = retorno_nocturno.where(es_apertura)
    serie_apertura = retorno_nocturno_apertura.dropna()

    # Desv. típica de los retornos nocturnos de los n_dias días hábiles
    # previos (excluyendo el día actual mediante shift(1), causal).
    std_sub = serie_apertura.rolling(n_dias, min_periods=n_dias).std().shift(1)
    std_nocturno_apertura = std_sub.reindex(df.index)

    out = pd.DataFrame(index=df.index)
    out["retorno_nocturno"] = retorno_nocturno
    out["std_nocturno_apertura"] = std_nocturno_apertura
    out["close_sesion_anterior"] = close_sesion_anterior
    out["es_apertura"] = es_apertura
    out["es_cierre"] = es_cierre
    return out


def generate_signals(df, hora_apertura, hora_cierre, umbral_desp, n_dias, hold_bars):
    ind = indicators(df, hora_apertura, hora_cierre, umbral_desp, n_dias, hold_bars)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    cond_entry = (
        ind["es_apertura"]
        & ind["std_nocturno_apertura"].notna()
        & (ind["retorno_nocturno"] < 0)
        & (ind["retorno_nocturno"].abs() > umbral_desp * ind["std_nocturno_apertura"])
    )

    in_position = False
    bars_in_trade = 0
    nivel_recuperacion = np.nan

    cond_entry_vals = cond_entry.values
    es_cierre_vals = ind["es_cierre"].values
    close_sesion_anterior_vals = ind["close_sesion_anterior"].values
    close_vals = close.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            salir = False
            if close_vals[i] >= nivel_recuperacion:
                salir = True
            elif bars_in_trade >= hold_bars:
                salir = True
            elif bool(es_cierre_vals[i]):
                salir = True

            if salir:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                nivel_recuperacion = np.nan
                continue

        if (not in_position) and bool(cond_entry_vals[i]):
            nivel = close_sesion_anterior_vals[i]
            if not math.isnan(nivel):
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                nivel_recuperacion = nivel

    return entries, exits