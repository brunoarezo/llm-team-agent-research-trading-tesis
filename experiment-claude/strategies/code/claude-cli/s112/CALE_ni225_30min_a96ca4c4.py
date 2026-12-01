import pandas as pd
import numpy as np

PARAM_SPACE = {
    "offset_barras": (1, 8, "int"),
    "gap_max": (0.5, 3.0, "float"),
    "hold_bars": (2, 16, "int"),
    "sl_atr": (0.5, 4.0, "float"),
}


def _atr20(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(20, min_periods=20).mean()


def _first_monday_bar_mask(df):
    dow = df.index.dayofweek
    is_monday = dow == 0
    day_key = df.index.normalize()
    day_key_arr = day_key.values
    is_monday_arr = np.asarray(is_monday)
    first_bar = np.zeros(len(df), dtype=bool)
    prev_day = None
    for i in range(len(df)):
        d = day_key_arr[i]
        if is_monday_arr[i] and d != prev_day:
            first_bar[i] = True
        prev_day = d
    return pd.Series(first_bar, index=df.index), pd.Series(is_monday_arr, index=df.index)


def indicators(df, offset_barras, gap_max, hold_bars, sl_atr):
    atr = _atr20(df)
    first_bar_mask, is_monday = _first_monday_bar_mask(df)

    prev_close = df["close"].shift(1)
    open_gap = df["open"] - prev_close
    open_gap_atr = open_gap / atr.replace(0, np.nan)

    # Valor del hueco de apertura del lunes (en unidades de ATR), propagado
    # hacia adelante dentro del mismo día lunes usando solo información ya
    # conocida en cada barra (la barra de apertura ya cerrada).
    monday_open_gap_atr = open_gap_atr.where(first_bar_mask)
    day_key = df.index.normalize()
    day_key_series = pd.Series(day_key, index=df.index)
    monday_gap_by_day = monday_open_gap_atr.groupby(day_key_series).transform(
        lambda s: s.ffill()
    )

    # Contador de barras desde la primera barra del lunes (0 = primera barra).
    monday_bar_count = is_monday.astype(int).groupby(day_key_series).cumsum() - 1
    monday_bar_count = monday_bar_count.where(is_monday)

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr
    out["is_monday"] = is_monday.astype(float)
    out["first_monday_bar"] = first_bar_mask.astype(float)
    out["open_gap_atr"] = open_gap_atr
    out["monday_open_gap_atr"] = monday_gap_by_day
    out["monday_bar_count"] = monday_bar_count
    return out


def generate_signals(df, offset_barras, gap_max, hold_bars, sl_atr):
    ind = indicators(df, offset_barras, gap_max, hold_bars, sl_atr)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    monday_bar_count = ind["monday_bar_count"]
    monday_gap = ind["monday_open_gap_atr"]
    atr = ind["atr20"]

    # Condición de entrada: barra del lunes en la posición offset_barras
    # (0 = primera barra, así que offset_barras>=1 evita el hueco de apertura),
    # con el hueco de la primera barra del lunes ya conocido (no excesivo),
    # y ATR disponible.
    entry_condition = (
        (monday_bar_count == offset_barras)
        & monday_gap.notna()
        & (monday_gap <= gap_max)
        & atr.notna()
    )
    entries = entry_condition.fillna(False)

    idx_positions = np.where(entries.values)[0]

    low = df["low"].values
    atr_vals = atr.values

    in_position = False
    bars_held = 0
    stop_level = -np.inf
    entry_pos_set = set(idx_positions.tolist())

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_sl = low[i] < stop_level
            hit_time = bars_held >= hold_bars
            if hit_sl or hit_time:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                stop_level = -np.inf

        if (not in_position) and (i in entry_pos_set):
            in_position = True
            bars_held = 0
            entry_atr = atr_vals[i]
            stop_level = low[i] - sl_atr * entry_atr

    return entries, exits