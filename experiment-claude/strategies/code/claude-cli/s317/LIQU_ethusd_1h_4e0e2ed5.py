import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ret": (5, 30, "int"),
    "n_vol": (20, 100, "int"),
    "k_sigma": (0.5, 3.0, "float"),
    "hold_max": (6, 72, "int"),
    "range_thresh": (0.15, 0.5, "float"),
}


def indicators(df, n_ret, n_vol, k_sigma, hold_max, range_thresh):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno de barra a barra (causal)
    ret1 = close.pct_change()

    # Retorno acumulado sobre las últimas n_ret barras (solo pasado)
    cum_ret = close.pct_change(n_ret)

    # Volatilidad de los retornos de n_ret barras, estimada sobre una ventana
    # móvil de n_vol barras (solo pasado, sin center=True)
    vol_n_ret = ret1.rolling(n_ret).std()
    vol = vol_n_ret.rolling(n_vol).mean()

    # Posición del cierre dentro del rango de la barra
    rng = (high - low).replace(0, np.nan)
    bar_pos = (close - low) / rng

    # Media móvil de referencia para la salida
    sma = close.rolling(n_ret * 2).mean()

    # Día de la semana de la barra ACTUAL (información contemporánea, no futura):
    # Sábado=5, Domingo=6 -> bloque de fin de semana
    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_weekend = dow.isin([5, 6])
    is_monday = dow.eq(0)

    threshold = -k_sigma * vol

    out = pd.DataFrame(
        {
            "cum_ret": cum_ret,
            "vol": vol,
            "threshold": threshold,
            "bar_pos": bar_pos,
            "sma": sma,
            "is_weekend": is_weekend.astype(float),
            "is_monday": is_monday.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_ret, n_vol, k_sigma, hold_max, range_thresh):
    ind = indicators(df, n_ret, n_vol, k_sigma, hold_max, range_thresh)
    close = df["close"]

    # --- Entradas ---
    condicion_desplome = ind["cum_ret"] < ind["threshold"]
    condicion_rango_bajo = ind["bar_pos"] < range_thresh
    condicion_finde = ind["is_weekend"] > 0

    entries = (condicion_finde & condicion_desplome & condicion_rango_bajo).fillna(False)

    # --- Salidas ---
    # 1) Recuperación de la media móvil (dato de la barra actual, causal)
    exit_sma = close > ind["sma"]

    # 2) Forzar cierre en el primer contacto con el lunes: se evalúa con el
    #    día de la semana de la barra ACTUAL, nunca de una barra futura.
    exit_monday = ind["is_monday"] > 0

    # 3) Salida por tiempo máximo en la operación (hold_max barras), calculada
    #    de forma puramente causal: se propaga el índice de la última entrada
    #    hacia adelante (ffill), nunca hacia atrás, y se compara con la
    #    posición de la barra actual.
    n = len(df)
    bar_idx = np.arange(n)
    entry_bar = pd.Series(np.where(entries.values, bar_idx, np.nan), index=df.index)
    last_entry_bar = entry_bar.ffill()
    bars_since_entry = bar_idx - last_entry_bar.values
    exit_hold = pd.Series(bars_since_entry >= hold_max, index=df.index)
    exit_hold = exit_hold & last_entry_bar.notna()

    exits = (exit_sma.fillna(False) | exit_monday.fillna(False) | exit_hold.fillna(False))

    return entries, exits