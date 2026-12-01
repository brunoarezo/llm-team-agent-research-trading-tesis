import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sweep": (5, 30, "int"),
    "trend_n": (10, 100, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_sweep, trend_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Mínimo de las N barras ANTERIORES a la actual (no incluye la barra t,
    # por eso el shift(1) antes del rolling: nada de datos futuros).
    prior_min_low = low.shift(1).rolling(window=n_sweep, min_periods=n_sweep).min()

    # Filtro de régimen alcista: SMA del cierre calculada solo hasta la
    # barra actual (inclusive), sin mirar hacia adelante.
    sma_trend = close.rolling(window=trend_n, min_periods=trend_n).mean()

    mid_range = (high + low) / 2.0

    sweep_depth = prior_min_low - low        # positivo si la barra perforó el mínimo previo
    reclaim = close - prior_min_low          # positivo si el cierre recuperó el nivel
    trend_strength = close - sma_trend       # positivo si el cierre está sobre la tendencia
    position_in_range = close - mid_range    # positivo si cierra en la mitad superior

    out = pd.DataFrame(
        {
            "prior_min_low": prior_min_low,
            "sma_trend": sma_trend,
            "mid_range": mid_range,
            "sweep_depth": sweep_depth,
            "reclaim": reclaim,
            "trend_strength": trend_strength,
            "position_in_range": position_in_range,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_sweep, trend_n, hold_max):
    ind = indicators(df, n_sweep, trend_n, hold_max)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Condición de barrido con recuperación intrabarra + filtro de tendencia
    # + cierre en la mitad superior del rango. Todo evaluado con la barra t
    # ya cerrada (rolling con shift evita cualquier fuga de información).
    entry_cond = (
        (low < ind["prior_min_low"])
        & (close > ind["prior_min_low"])
        & (close > ind["sma_trend"])
        & (close > ind["mid_range"])
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_cond_vals = entry_cond.to_numpy()
    high_vals = high.to_numpy()
    low_vals = low.to_numpy()
    close_vals = close.to_numpy()

    in_position = False
    fill_idx = -1
    high_entry = np.nan
    low_entry = np.nan

    for i in range(n):
        if in_position:
            bars_since_fill = i - fill_idx + 1
            exit_now = False
            if close_vals[i] > high_entry:
                exit_now = True
            elif close_vals[i] < low_entry:
                exit_now = True
            elif bars_since_fill >= hold_max:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                fill_idx = -1
                high_entry = np.nan
                low_entry = np.nan
        else:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                # La barra de entrada (barrida/recuperada) es la barra t;
                # la ejecución real ocurre en la apertura de t+1, de ahí
                # que el conteo de tiempo y las referencias high/low
                # empiecen a evaluarse desde la barra siguiente.
                high_entry = high_vals[i]
                low_entry = low_vals[i]
                fill_idx = i + 1
                in_position = True

    return entries, exits