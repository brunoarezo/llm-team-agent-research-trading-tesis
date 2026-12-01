import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "open_hour": (0.0, 20.0, "float"),
    "quantile_thresh": (0.05, 0.4, "float"),
    "hold_bars": (2, 12, "int"),
    "up_mult": (0.5, 4.0, "float"),
    "atr_n": (5, 30, "int"),
}


def _week_id(idx):
    # Semana calendario lunes-domingo. Solo agrupa fechas, no usa precios.
    return pd.Series(idx.to_period("W-SUN"), index=idx)


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)  # barra anterior, nunca futura
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=int(atr_n), min_periods=int(atr_n)).mean()


def _entry_bar_offset(open_hour):
    # Mapea la "hora" configurable a un desplazamiento de barra (0..5) dentro
    # del primer día de la semana, en vez de comparar contra una hora de reloj
    # que puede no existir en el índice (causa típica de "nunca dispara").
    offset = int(round(open_hour / 4.0))
    return max(0, min(offset, 5))


def _prev_week_stats(df, week_id):
    grouped = df.groupby(week_id)
    w_high = grouped["high"].max()
    w_low = grouped["low"].min()
    last_close = grouped["close"].last()
    last_open = grouped["open"].last()

    # shift(1) sobre la serie agregada por semana = semana previa completa,
    # nunca la semana en curso. Esto es estrictamente pasado.
    prev_w_high = week_id.map(w_high.shift(1))
    prev_w_low = week_id.map(w_low.shift(1))
    prev_last_close = week_id.map(last_close.shift(1))
    prev_last_open = week_id.map(last_open.shift(1))

    return prev_w_high, prev_w_low, prev_last_close, prev_last_open


def indicators(df, open_hour, quantile_thresh, hold_bars, up_mult, atr_n):
    week_id = _week_id(df.index)

    prev_high, prev_low, prev_close, prev_open = _prev_week_stats(df, week_id)

    prev_week_return = (prev_close - prev_open) / prev_open
    week_range = (prev_high - prev_low).replace(0, np.nan)
    prev_week_close_pos = (prev_close - prev_low) / week_range

    atr = _atr(df, atr_n)

    bar_pos_in_week = df.groupby(week_id).cumcount()
    target_pos = _entry_bar_offset(open_hour)
    is_target_bar = (bar_pos_in_week == target_pos).astype(float)

    weak_close = (prev_week_return < 0) & (prev_week_close_pos <= quantile_thresh)
    weak_close = weak_close.fillna(False)

    entry_signal_raw = (is_target_bar.astype(bool) & weak_close & atr.notna()).astype(float)

    out = pd.DataFrame(
        {
            "prev_week_return": prev_week_return,
            "prev_week_close_pos": prev_week_close_pos,
            "atr": atr,
            "bar_pos_in_week": bar_pos_in_week.astype(float),
            "entry_signal_raw": entry_signal_raw,
        },
        index=df.index,
    )
    return out


def generate_signals(df, open_hour, quantile_thresh, hold_bars, up_mult, atr_n):
    ind = indicators(df, open_hour, quantile_thresh, hold_bars, up_mult, atr_n)
    raw_entry = ind["entry_signal_raw"].values.astype(bool)
    atr_vals = ind["atr"].values
    close_vals = df["close"].values

    n = len(df)
    ent_arr = np.zeros(n, dtype=bool)
    exi_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0
    hold_bars = int(hold_bars)

    for i in range(n):
        if not in_position:
            if raw_entry[i] and not math.isnan(atr_vals[i]):
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_held = 0
                ent_arr[i] = True
        else:
            bars_held += 1
            target = entry_price + up_mult * entry_atr
            if close_vals[i] >= target or bars_held >= hold_bars:
                exi_arr[i] = True
                in_position = False

    entries = pd.Series(ent_arr, index=df.index)
    exits = pd.Series(exi_arr, index=df.index)
    return entries, exits