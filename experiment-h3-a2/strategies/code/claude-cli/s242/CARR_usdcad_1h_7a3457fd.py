import pandas as pd
import numpy as np

PARAM_SPACE = {
    "roll_hour": (0, 23, "int"),
    "atr_n": (3, 24, "int"),
    "atr_largo": (30, 200, "int"),
    "mult_calma": (0.5, 1.5, "float"),
    "hold_bars": (6, 42, "int"),
}


def indicators(df, roll_hour, atr_n, atr_largo, mult_calma, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # Rango verdadero medio del tramo reciente (barras ya cerradas)
    atr_short = tr.rolling(atr_n).mean()
    # Media de ese ATR corto sobre una ventana larga: nivel "normal" de calma
    atr_baseline = atr_short.rolling(atr_largo).mean()
    calm_ratio = atr_short / atr_baseline

    # Mínimo de las atr_n barras usadas para medir el rango: referencia de corte de cola
    min_prior_low = low.rolling(atr_n).min()

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr_short": atr_short,
            "atr_baseline": atr_baseline,
            "calm_ratio": calm_ratio,
            "min_prior_low": min_prior_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, roll_hour, atr_n, atr_largo, mult_calma, hold_bars):
    ind = indicators(df, roll_hour, atr_n, atr_largo, mult_calma, hold_bars)

    # Todo lo usado para decidir la entrada de la barra actual proviene de
    # barras estrictamente anteriores (ya cerradas antes de esta barra).
    atr_short_prev = ind["atr_short"].shift(1)
    atr_baseline_prev = ind["atr_baseline"].shift(1)
    min_prior_low_prev = ind["min_prior_low"].shift(1)

    hour = df.index.hour
    is_roll_bar = hour == roll_hour
    calm_ok = atr_short_prev < (mult_calma * atr_baseline_prev)

    entry_signal = (
        is_roll_bar
        & calm_ok
        & atr_short_prev.notna()
        & atr_baseline_prev.notna()
        & min_prior_low_prev.notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].values
    entry_vals = entry_signal.values
    stop_ref_vals = min_prior_low_prev.values

    in_position = False
    bars_in_pos = 0
    stop_level = -np.inf

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            # Salida inmediata: corte de cola por debajo del mínimo previo a la entrada
            if close_vals[i] < stop_level:
                exits.iat[i] = True
                in_position = False
                bars_in_pos = 0
                stop_level = -np.inf
                continue
            # Salida programada: fin del tramo de financiación mantenido
            if bars_in_pos >= hold_bars:
                exits.iat[i] = True
                in_position = False
                bars_in_pos = 0
                stop_level = -np.inf
                continue
        else:
            if entry_vals[i]:
                entries.iat[i] = True
                in_position = True
                bars_in_pos = 0
                ref = stop_ref_vals[i]
                stop_level = ref if not np.isnan(ref) else -np.inf

    return entries, exits