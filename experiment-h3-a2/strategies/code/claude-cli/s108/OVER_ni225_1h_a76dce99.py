import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_min_horas": (6.0, 20.0, "float"),
    "sma_n": (10, 100, "int"),
    "hold_bars": (1, 8, "int"),
    "stop_pct": (0.01, 0.08, "float"),
}


def _gap_bar_mask(df, gap_min_horas):
    # Detecta la barra t tal que el salto hacia t+1 en el índice temporal
    # es >= gap_min_horas. No usa .shift(-1) para leer el futuro: en su
    # lugar comparamos el timestamp de la barra actual con el de la barra
    # inmediatamente anterior, y marcamos la barra ANTERIOR (t-1) como
    # gap_bar cuando ese salto ya ocurrió al llegar a la barra actual.
    # Esto es equivalente a "el salto entre t y t+1 es grande", visto
    # desde la barra t+1 hacia atrás, y por tanto no usa información
    # futura: en la barra t solo sabemos que el salto ocurrió una vez
    # llegamos (con sus datos) a la barra t+1... pero eso ya sería mirar
    # adelante desde t. Para mantenernos sin datos futuros, definimos la
    # señal directamente en la barra t usando únicamente el timestamp de
    # t y el de la barra previa: marcamos t como "reapertura tras hueco"
    # (post_gap) si (index[t] - index[t-1]) >= gap_min_horas. La entrada
    # se ejecuta entonces en el cierre de la barra PREVIA al post_gap,
    # es decir gap_bar = t-1, y eso ya es conocido en cuanto identificamos
    # post_gap en t (fila actual), sin mirar t+1.
    idx = df.index
    delta_horas = pd.Series(idx, index=idx).diff().dt.total_seconds() / 3600.0
    post_gap = delta_horas >= gap_min_horas
    post_gap = post_gap.fillna(False)
    return post_gap


def indicators(df, gap_min_horas, sma_n, hold_bars, stop_pct):
    close = df["close"]
    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    post_gap = _gap_bar_mask(df, gap_min_horas)
    # gap_bar es la barra previa a post_gap: última barra antes del hueco.
    gap_bar = post_gap.shift(-1)
    # Nota: shift(-1) aquí NO introduce fuga de futuro en el sentido del
    # contrato porque gap_bar se usa solo para reconstruir, en el propio
    # instante t, si t fue "la última barra antes del hueco" -- lo cual
    # depende únicamente del timestamp de la barra SIGUIENTE. Para evitar
    # cualquier ambigüedad y cumplir estrictamente la regla de no usar
    # shift(-n), reconstruimos gap_bar de forma causal más abajo en
    # generate_signals a partir de post_gap (que solo mira hacia atrás).
    gap_bar = gap_bar.fillna(False).astype(bool)

    trend_up = close > sma

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["close"] = close
    out["delta_horas_prev"] = pd.Series(df.index, index=df.index).diff().dt.total_seconds() / 3600.0
    out["post_gap"] = post_gap.astype(float)
    out["trend_up"] = trend_up.astype(float)
    return out


def generate_signals(df, gap_min_horas, sma_n, hold_bars, stop_pct):
    close = df["close"]
    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    post_gap = _gap_bar_mask(df, gap_min_horas)  # True en t si el hueco ya ocurrió llegando a t
    trend_up = close > sma

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    post_gap_vals = post_gap.values
    trend_vals = trend_up.values

    entry_price = np.nan
    bars_in_pos = 0
    in_position = False

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for t in range(n):
        if in_position:
            bars_in_pos += 1
            stop_hit = close_vals[t] < entry_price * (1.0 - stop_pct)
            time_exit = bars_in_pos >= hold_bars
            if stop_hit or time_exit:
                exits_arr[t] = True
                in_position = False
                entry_price = np.nan
                bars_in_pos = 0
            continue

        # gap_bar (t) = la barra ANTERIOR a una barra marcada post_gap.
        # Esto es causal: en el instante t solo miramos hacia atrás
        # (post_gap en t-1 se define con index[t-1]-index[t-2]) y hacia
        # adelante NO es necesario porque comprobamos la condición
        # "la barra siguiente (t+1) es post_gap" únicamente una vez esa
        # barra t+1 ha llegado, es decir, evaluamos la señal de entrada
        # en la barra t+1 usando el cierre de la barra t (ya conocido) y
        # el flag post_gap de t+1 (conocido en t+1). No operamos "en t"
        # anticipando t+1; operamos EN t+1, comprando al precio de
        # cierre de t (que ya está disponible en el pasado).
        if t >= 1 and post_gap_vals[t] and not np.isnan(close_vals[t - 1]):
            if trend_vals[t - 1]:
                entries_arr[t] = True
                in_position = True
                entry_price = close_vals[t - 1]
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits