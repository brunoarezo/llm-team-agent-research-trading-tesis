import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "gap_horas": (24.0, 96.0, "float"),
    "k_gap": (0.3, 3.0, "float"),
    "rec_frac": (0.1, 0.9, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, atr_n, gap_horas, k_gap, rec_frac, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    # ATR "hasta el cierre del viernes": el valor conocido en la barra anterior
    atr_prev = atr.shift(1)

    time_diff_hours = df.index.to_series().diff().dt.total_seconds() / 3600.0
    is_first_bar_of_week = time_diff_hours > gap_horas

    gap_price = open_ - prev_close
    gap_norm = gap_price / atr_prev

    close_minus_low = close - low

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_prev": atr_prev,
            "time_diff_hours": time_diff_hours,
            "is_first_bar_of_week": is_first_bar_of_week.astype(float),
            "gap_price": gap_price,
            "gap_norm": gap_norm,
            "close_minus_low": close_minus_low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, gap_horas, k_gap, rec_frac, hold_max):
    ind = indicators(df, atr_n, gap_horas, k_gap, rec_frac, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    low = df["low"].values
    is_first = ind["is_first_bar_of_week"].values
    gap_norm = ind["gap_norm"].values
    gap_price = ind["gap_price"].values
    atr_prev = ind["atr_prev"].values
    close_minus_low = ind["close_minus_low"].values

    # Candidato de entrada: primera barra de la semana con hueco bajista
    # relevante y que ya deja de extenderse dentro de la propia barra.
    entry_candidate = (
        (is_first > 0.5)
        & ~np.isnan(gap_norm)
        & (gap_norm < -k_gap)
        & (close_minus_low > 0)
    )

    in_position = False
    bars_held = 0
    target_price = np.nan
    stop_price = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            c = close[i]
            do_exit = False
            if c >= target_price:
                do_exit = True
            elif c < stop_price:
                do_exit = True
            elif bars_held >= hold_max:
                do_exit = True

            if do_exit:
                exits.iloc[i] = True
                in_position = False
                target_price = np.nan
                stop_price = np.nan
        else:
            if i >= 1 and entry_candidate[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

                prev_close = df["close"].iloc[i - 1]
                gp = gap_price[i]
                # Objetivo de recuperación parcial del hueco
                target_price = prev_close - (1.0 - rec_frac) * abs(gp)

                atr_val = atr_prev[i]
                if np.isnan(atr_val):
                    atr_val = 0.0
                stop_price = low[i] - 0.5 * atr_val

    return entries, exits