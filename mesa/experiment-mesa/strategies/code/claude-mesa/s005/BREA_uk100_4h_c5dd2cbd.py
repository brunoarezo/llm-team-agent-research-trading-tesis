import numpy as np
import pandas as pd

PARAM_SPACE = {
    "pen_atr": (0.05, 0.6, "float"),
    "tp_atr": (0.8, 3.0, "float"),
    "stop_atr": (0.5, 2.0, "float"),
    "hold_max": (4, 24, "int"),
}


def _compute_atr_pdh(df):
    """Devuelve (atr, pdh) alineados con df.index, sin usar informacion futura."""
    hours = df.index.hour

    # --- ATR(14) calculado solo sobre barras distintas de 00:00 ---
    mask_non_midnight = hours != 0
    sub = df.loc[mask_non_midnight, ["high", "low", "close"]]
    prev_close_sub = sub["close"].shift(1)
    tr1 = sub["high"] - sub["low"]
    tr2 = (sub["high"] - prev_close_sub).abs()
    tr3 = (sub["low"] - prev_close_sub).abs()
    tr_sub = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr_sub = tr_sub.rolling(14).mean()
    # se reindexa a todas las barras: solo rellena hacia adelante (ffill),
    # nunca usa valores futuros.
    atr = atr_sub.reindex(df.index).ffill()

    # --- PDH: maximo de los highs de las barras 04/08/12/16/20 de la jornada CERRADA previa ---
    pdh_hours_mask = hours.isin([4, 8, 12, 16, 20])
    high_for_pdh = df["high"].where(pdh_hours_mask)
    day_key = df.index.date
    daily_max = pd.Series(high_for_pdh.values, index=df.index).groupby(day_key).max()
    daily_max_prev = daily_max.shift(1)  # jornada cerrada inmediatamente anterior con barras
    day_key_series = pd.Series(day_key, index=df.index)
    pdh = day_key_series.map(daily_max_prev)
    pdh.index = df.index

    return atr, pdh


def indicators(df, pen_atr, tp_atr, stop_atr, hold_max):
    atr, pdh = _compute_atr_pdh(df)
    threshold = pdh + pen_atr * atr
    out = pd.DataFrame(
        {
            "atr": atr,
            "pdh": pdh,
            "threshold": threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, pen_atr, tp_atr, stop_atr, hold_max):
    atr, pdh = _compute_atr_pdh(df)
    threshold = pdh + pen_atr * atr

    hours = df.index.hour
    dates = df.index.date
    close = df["close"].values
    high = df["high"].values
    low = df["low"].values
    atr_vals = atr.values
    threshold_vals = threshold.values
    hours_vals = hours.values
    hold_max = int(hold_max)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_since_entry = 0
    pending_exit = False
    last_entry_date = None

    for i in range(n):
        if in_position:
            if pending_exit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_since_entry = 0
                pending_exit = False
            else:
                bars_since_entry += 1
                touched_tp = high[i] >= entry_price + tp_atr * entry_atr
                touched_sl = low[i] <= entry_price - stop_atr * entry_atr
                time_exit = bars_since_entry >= hold_max
                if touched_tp or touched_sl or time_exit:
                    if hours_vals[i] == 0:
                        pending_exit = True
                    else:
                        exits[i] = True
                        in_position = False
                        entry_price = np.nan
                        entry_atr = np.nan
                        bars_since_entry = 0
                        pending_exit = False

        if (not in_position) and (not pending_exit):
            if hours_vals[i] == 8 or hours_vals[i] == 12:
                if dates[i] != last_entry_date:
                    th = threshold_vals[i]
                    a = atr_vals[i]
                    if np.isfinite(th) and np.isfinite(a) and close[i] > th:
                        entries[i] = True
                        in_position = True
                        entry_price = close[i]
                        entry_atr = a
                        bars_since_entry = 0
                        last_entry_date = dates[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits