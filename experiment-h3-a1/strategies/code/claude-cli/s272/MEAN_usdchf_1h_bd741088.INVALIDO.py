import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "umbral_gap": (0.3, 3.0, "float"),
    "recuperacion_frac": (0.2, 0.9, "float"),
    "hold_max": (10, 150, "int"),
}


def _week_id(idx):
    iso = idx.isocalendar()
    return iso["year"].astype(str) + "-" + iso["week"].astype(str).str.zfill(2)


def indicators(df, atr_n, umbral_gap, recuperacion_frac, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    # ATR conocido antes de que la barra en curso complete su rango
    atr_ref = atr.shift(1)

    wid = _week_id(df.index)
    is_week_start = wid.ne(wid.shift(1))
    is_week_start.iloc[0] = False

    # close de la última barra de la semana anterior = close de la fila previa
    prev_week_close = close.shift(1)
    gap = open_ - prev_week_close
    gap_atr = gap / atr_ref.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["gap"] = gap
    out["gap_atr"] = gap_atr
    out["is_week_start"] = is_week_start.astype(float)
    out["prev_week_close"] = prev_week_close
    return out


def generate_signals(df, atr_n, umbral_gap, recuperacion_frac, hold_max):
    ind = indicators(df, atr_n, umbral_gap, recuperacion_frac, hold_max)

    is_week_start = ind["is_week_start"] > 0.5
    gap_atr = ind["gap_atr"]
    gap = ind["gap"]
    prev_week_close = ind["prev_week_close"]

    # Condición evaluada EN la barra de apertura semanal (usa su open, ya
    # conocido en cuanto la barra arranca), pero la operación solo se activa
    # una barra después, cuando esa barra de apertura ya cerró del todo.
    raw_signal = is_week_start & (gap_atr < -umbral_gap)

    entries_bool = raw_signal.shift(1, fill_value=False).astype(bool)
    ref_gap = gap.shift(1)
    ref_close = prev_week_close.shift(1)

    n = len(df)
    close = df["close"].to_numpy()
    entries_arr = entries_bool.to_numpy()
    ref_gap_arr = ref_gap.to_numpy()
    ref_close_arr = ref_close.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    entry_i = -1
    target = np.nan

    for i in range(n):
        if not in_pos:
            if entries_arr[i] and not np.isnan(ref_close_arr[i]) and not np.isnan(ref_gap_arr[i]):
                in_pos = True
                entry_i = i
                target = ref_close_arr[i] - (1.0 - recuperacion_frac) * abs(ref_gap_arr[i])
            continue

        bars_held = i - entry_i
        if close[i] >= target or bars_held >= hold_max:
            exits_arr[i] = True
            in_pos = False

    entries = entries_bool
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits