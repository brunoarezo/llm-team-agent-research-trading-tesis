import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras_rango": (10, 80, "int"),
    "margen_bps": (0.0, 80.0, "float"),
    "salida_fraccion": (0.1, 1.5, "float"),
    "hold_max": (5, 100, "int"),
}


def indicators(df, n_barras_rango, margen_bps, salida_fraccion, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Máximo de cierres de las n_barras_rango barras ANTERIORES a la actual
    # (shift(1) excluye la barra en curso, sin usar información futura).
    prev_close_max = close.shift(1).rolling(n_barras_rango).max()

    # Nivel de ruptura con margen en bps.
    breakout_level = prev_close_max * (1.0 + margen_bps / 10000.0)

    # Posición del cierre dentro del rango propio de la barra (0 = low, 1 = high).
    bar_range = high - low
    bar_pos = (close - low) / bar_range.replace(0, np.nan)

    # Rango medio de las n_barras_rango barras previas (para calibrar la salida).
    prev_range_mean = bar_range.shift(1).rolling(n_barras_rango).mean()

    return pd.DataFrame(
        {
            "breakout_level": breakout_level,
            "bar_pos": bar_pos,
            "prev_range_mean": prev_range_mean,
        },
        index=df.index,
    )


def generate_signals(df, n_barras_rango, margen_bps, salida_fraccion, hold_max):
    ind = indicators(df, n_barras_rango, margen_bps, salida_fraccion, hold_max)

    close = df["close"].to_numpy()
    breakout_level = ind["breakout_level"].to_numpy()
    bar_pos = ind["bar_pos"].to_numpy()
    prev_range_mean = ind["prev_range_mean"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    exit_threshold = np.nan
    bars_in_trade = 0

    for t in range(n):
        if not in_position:
            level = breakout_level[t]
            pos = bar_pos[t]
            if not np.isnan(level) and not np.isnan(pos):
                cond_breakout = close[t] > level
                cond_strong_close = pos > (2.0 / 3.0)
                if cond_breakout and cond_strong_close:
                    entries[t] = True
                    in_position = True
                    bars_in_trade = 0
                    rng_ref = prev_range_mean[t]
                    if np.isnan(rng_ref):
                        rng_ref = 0.0
                    exit_threshold = level - salida_fraccion * rng_ref
        else:
            bars_in_trade += 1
            cond_stop = close[t] < exit_threshold
            cond_time = bars_in_trade >= hold_max
            if cond_stop or cond_time:
                exits[t] = True
                in_position = False
                exit_threshold = np.nan

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)