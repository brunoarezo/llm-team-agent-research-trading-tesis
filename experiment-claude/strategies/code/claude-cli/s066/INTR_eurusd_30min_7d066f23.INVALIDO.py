import numpy as np
import pandas as pd

PARAM_SPACE = {
    "rango_n": (10, 60, "int"),      # nº de barras de 30min usadas para construir el rango de referencia y el ATR
    "k_atr": (0.2, 2.0, "float"),    # múltiplo del ATR que debe superar el desplazamiento por debajo del rango
    "frac_rechazo": (0.45, 0.9, "float"),  # posición mínima del cierre dentro de su propio rango (rechazo)
    "stop_atr": (1.0, 4.5, "float"), # múltiplo del ATR para el stop de protección
    "hold_max": (4, 48, "int"),      # nº máximo de barras que se mantiene la posición abierta
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, rango_n, k_atr, frac_rechazo, stop_atr, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(rango_n, min_periods=rango_n).mean()

    # Rango de referencia: min/max de las 'rango_n' barras CERRADAS anteriores
    # (shift(1) excluye la barra actual para no incorporar su propio low/high).
    ref_min = low.rolling(rango_n, min_periods=rango_n).min().shift(1)
    ref_max = high.rolling(rango_n, min_periods=rango_n).max().shift(1)

    bar_range = (high - low).replace(0.0, np.nan)
    close_pos_in_bar = (close - low) / bar_range

    atr_safe = atr.replace(0.0, np.nan)
    dist_below_atr = (ref_min - close) / atr_safe
    dist_above_atr = (close - ref_max) / atr_safe

    out = pd.DataFrame(
        {
            "atr": atr,
            "ref_min": ref_min,
            "ref_max": ref_max,
            "close_pos_in_bar": close_pos_in_bar,
            "dist_below_atr": dist_below_atr,
            "dist_above_atr": dist_above_atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, rango_n, k_atr, frac_rechazo, stop_atr, hold_max):
    ind = indicators(df, rango_n, k_atr, frac_rechazo, stop_atr, hold_max)

    close = df["close"]
    hour = df.index.hour
    in_window = (hour >= 13) & (hour < 18)

    cond_dist = ind["dist_below_atr"] > k_atr
    cond_rechazo = ind["close_pos_in_bar"] >= frac_rechazo

    raw_entry = (cond_dist & cond_rechazo & in_window).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ref_min_vals = ind["ref_min"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    close_vals = close.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    in_position = False
    entry_price = np.nan
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            c = close_vals[i]
            rm = ref_min_vals[i]
            atrv = atr_vals[i]

            exit_now = False
            if not np.isnan(rm) and c > rm:
                exit_now = True
            if bars_in_pos >= hold_max:
                exit_now = True
            if not np.isnan(atrv) and c < (entry_price - stop_atr * atrv):
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_pos = 0

    return entries, exits