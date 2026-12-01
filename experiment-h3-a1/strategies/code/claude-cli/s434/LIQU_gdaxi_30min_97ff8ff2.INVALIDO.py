import pandas as pd
import numpy as np

PARAM_SPACE = {
    "push_atr": (0.5, 2.5, "float"),
    "atr_window": (10, 60, "int"),
    "vol_mult": (0.8, 2.5, "float"),
    "hold_bars": (1, 5, "int"),
    "take_frac": (0.2, 0.8, "float"),
}


def _close_bar_mask(df):
    # Barra que contiene el cierre del contado alemán (17:30 CET aprox,
    # bar de 30 min cuyo cierre de barra cae en torno a las 17:30).
    idx = pd.DatetimeIndex(df.index)
    return (idx.hour == 17) & (idx.minute == 30)


def indicators(df, push_atr, atr_window, vol_mult, hold_bars, take_frac):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean()

    bar_ret = close.pct_change()

    idx = pd.DatetimeIndex(df.index)
    hour_min_key = idx.hour * 100 + idx.minute
    hour_min_series = pd.Series(hour_min_key, index=df.index)

    # Media del volumen de la misma barra horaria en los últimos 20 días,
    # calculada solo con información pasada (shift(1) antes de agrupar y
    # rolling hacia atrás por grupo).
    vol_shifted = volume.shift(1)
    tmp = pd.DataFrame({"hm": hour_min_series, "vol": vol_shifted})
    avg_vol_same_slot = tmp.groupby("hm")["vol"].transform(
        lambda s: s.rolling(20, min_periods=1).mean()
    )

    is_close_bar = _close_bar_mask(df)

    push_magnitude = (-bar_ret) * atr  # magnitud en precio, solo relevante si negativo
    push_ratio = (-bar_ret * close.shift(1)) / atr.replace(0, np.nan)
    vol_ratio = volume / avg_vol_same_slot.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_ret"] = bar_ret
    out["is_close_bar"] = is_close_bar
    out["avg_vol_same_slot"] = avg_vol_same_slot
    out["vol_ratio"] = vol_ratio
    out["push_ratio"] = push_ratio
    out["push_atr_threshold"] = push_atr
    out["vol_mult_threshold"] = vol_mult
    return out


def generate_signals(df, push_atr, atr_window, vol_mult, hold_bars, take_frac):
    ind = indicators(df, push_atr, atr_window, vol_mult, hold_bars, take_frac)

    close = df["close"]
    n = len(df)
    idx = df.index

    is_close_bar = ind["is_close_bar"].fillna(False).to_numpy()
    bar_ret = ind["bar_ret"].fillna(0.0).to_numpy()
    push_ratio = ind["push_ratio"].fillna(-np.inf).to_numpy()
    vol_ratio = ind["vol_ratio"].fillna(-np.inf).to_numpy()

    entry_cond = (
        is_close_bar
        & (bar_ret < 0)
        & (push_ratio > push_atr)
        & (vol_ratio > vol_mult)
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    dates = pd.DatetimeIndex(idx).normalize()
    close_arr = close.to_numpy()

    i = 0
    while i < n:
        if entry_cond[i]:
            entries[i] = True
            entry_price = close_arr[i]
            entry_push_magnitude = entry_price * abs(bar_ret[i])
            target_price = entry_price + take_frac * entry_push_magnitude
            same_day = dates == dates[i]
            day_positions = np.where(same_day)[0]
            last_day_idx = day_positions[-1] if len(day_positions) > 0 else n - 1

            exit_idx = min(i + hold_bars, n - 1)
            # Buscar salida anticipada por recuperación de precio o por fin de día
            j = i + 1
            found = False
            while j <= exit_idx and j < n:
                if close_arr[j] >= target_price:
                    exits[j] = True
                    found = True
                    break
                if j >= last_day_idx:
                    exits[j] = True
                    found = True
                    break
                j += 1
            if not found:
                final_j = min(exit_idx, last_day_idx, n - 1)
                exits[final_j] = True
                j = final_j

            i = j + 1
        else:
            i += 1

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits