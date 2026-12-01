import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "w_low": (3, 20, "int"),
    "frac_close": (0.2, 0.8, "float"),
    "k_range": (0.6, 2.6, "float"),
}

HOLD_BARS = 12  # presupuesto de ciclo constante: 2 jornadas de broker (4h x 12)
VOL_WINDOW = 100  # ventana constante para la media del rango verdadero


def indicators(df, w_low, frac_close, k_range):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # media del rango verdadero de las VOL_WINDOW barras anteriores (sin la actual)
    tr_mean_prev = tr.shift(1).rolling(window=VOL_WINDOW, min_periods=VOL_WINDOW).mean()

    # minimo de los low de las w_low barras anteriores (sin la actual)
    lowest_prev_low = low.shift(1).rolling(window=w_low, min_periods=w_low).min()

    bar_range = high - low
    close_pos = (close - low) / bar_range.replace(0, np.nan)

    sweep = low < lowest_prev_low
    recovered = close_pos >= (1 - frac_close)
    dislocation = tr >= (k_range * tr_mean_prev)

    is_broker_hour = df.index.to_series().dt.hour != 0
    is_broker_hour.index = df.index

    out = pd.DataFrame(
        {
            "true_range": tr,
            "tr_mean_prev": tr_mean_prev,
            "lowest_prev_low": lowest_prev_low,
            "bar_range": bar_range,
            "close_pos": close_pos,
            "sweep": sweep,
            "recovered": recovered,
            "dislocation": dislocation,
            "is_broker_hour": is_broker_hour,
            "sweep_high": high,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w_low, frac_close, k_range):
    ind = indicators(df, w_low, frac_close, k_range)

    entry_signal = (
        ind["sweep"]
        & ind["recovered"]
        & ind["dislocation"]
        & ind["is_broker_hour"]
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_broker_hour = ind["is_broker_hour"].values
    entry_sig = entry_signal.values
    sweep_high = ind["sweep_high"].values
    close_vals = df["close"].values

    in_position = False
    target_high = np.nan
    bars_held = 0
    pending_exit = False  # salida calculada pero diferida porque cae en barra no operable

    for i in range(n):
        if in_position:
            if pending_exit:
                if is_broker_hour[i]:
                    exits.iloc[i] = True
                    in_position = False
                    pending_exit = False
                    target_high = np.nan
                    bars_held = 0
                continue

            bars_held += 1
            hit_target = close_vals[i] > target_high
            budget_exhausted = bars_held >= HOLD_BARS

            if hit_target or budget_exhausted:
                if is_broker_hour[i]:
                    exits.iloc[i] = True
                    in_position = False
                    target_high = np.nan
                    bars_held = 0
                else:
                    pending_exit = True
            # si no se cumple ninguna condicion, se mantiene la posicion
        else:
            if entry_sig[i] and is_broker_hour[i]:
                entries.iloc[i] = True
                in_position = True
                target_high = sweep_high[i]
                bars_held = 0

    return entries, exits