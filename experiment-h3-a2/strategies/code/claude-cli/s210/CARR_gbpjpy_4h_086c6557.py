import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_devengo": (17, 23, "int"),
    "tendencia_n": (20, 80, "int"),
    "ultimo_n": (3, 12, "int"),
    "ret_mult": (0.5, 3.0, "float"),
    "hold_bars": (2, 10, "int"),
}


def indicators(df, hora_devengo, tendencia_n, ultimo_n, ret_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_tendencia = close.rolling(tendencia_n).mean()

    rango = (high - low).rolling(20).mean()

    max_ultimo_n = high.rolling(ultimo_n).max()
    retroceso = max_ultimo_n - close

    umbral_retroceso = ret_mult * rango

    es_hora_devengo = (df.index.hour == hora_devengo).astype(int)
    es_hora_devengo = pd.Series(es_hora_devengo, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["rango_medio_20"] = rango
    out["max_ultimo_n"] = max_ultimo_n
    out["retroceso"] = retroceso
    out["umbral_retroceso"] = umbral_retroceso
    out["es_hora_devengo"] = es_hora_devengo
    return out


def generate_signals(df, hora_devengo, tendencia_n, ultimo_n, ret_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, hora_devengo, tendencia_n, ultimo_n, ret_mult, hold_bars)

    # Todas las condiciones se evalúan con datos ya cerrados hasta la barra
    # actual (rolling incluye la barra actual, que ya está cerrada en el
    # momento de decidir la entrada sobre esa misma barra).
    condicion_tendencia = close > ind["sma_tendencia"]
    condicion_retroceso_somero = ind["retroceso"] < ind["umbral_retroceso"]
    es_barra_devengo = ind["es_hora_devengo"] == 1

    entries = (
        es_barra_devengo
        & condicion_tendencia
        & condicion_retroceso_somero
    ).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    low_arr = low.to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        stop_low = low_arr[i]
        limite_tiempo = min(i + hold_bars, n - 1)
        salida_ejecutada = False
        # Recorremos desde la barra siguiente a la entrada hasta el límite
        # de tiempo, buscando primero si el cierre cae por debajo del
        # mínimo de la barra de entrada (crash risk del carry).
        for j in range(i + 1, limite_tiempo + 1):
            if close_arr[j] < stop_low:
                exits.iloc[j] = True
                salida_ejecutada = True
                break
        if not salida_ejecutada and limite_tiempo > i:
            exits.iloc[limite_tiempo] = True

    entries = entries & ~exits

    return entries, exits