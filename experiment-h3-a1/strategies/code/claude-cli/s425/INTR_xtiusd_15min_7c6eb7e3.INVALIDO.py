import pandas as pd
import numpy as np

PARAM_SPACE = {
    "report_hour": (8, 20, "int"),
    "report_window_bars": (1, 8, "int"),
    "spike_thr": (0.001, 0.01, "float"),
    "hold_bars": (1, 16, "int"),
    "recover_frac": (0.1, 1.0, "float"),
}

# Miercoles fijo (Monday=0 ... Wednesday=2). No es parametro libre: no estaba
# en los parametros sugeridos de la idea.
REPORT_WEEKDAY = 2


def indicators(df, report_hour, report_window_bars, spike_thr, hold_bars, recover_frac):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    bar_return = (close - open_) / open_.replace(0, np.nan)

    rng = (high - low).replace(0, np.nan)
    range_pos = (close - low) / rng
    range_pos = range_pos.fillna(0.5)

    idx = df.index
    weekday = idx.weekday
    minutes_since_midnight = idx.hour * 60 + idx.minute

    window_start_min = report_hour * 60
    window_end_min = window_start_min + report_window_bars * 15

    is_report_day = (weekday == REPORT_WEEKDAY).astype(float)
    in_window = (
        (weekday == REPORT_WEEKDAY)
        & (minutes_since_midnight >= window_start_min)
        & (minutes_since_midnight < window_end_min)
    ).astype(float)

    out = pd.DataFrame(
        {
            "bar_return": bar_return,
            "range_pos": range_pos,
            "is_report_day": is_report_day,
            "in_window": in_window,
        },
        index=df.index,
    )
    return out


def generate_signals(df, report_hour, report_window_bars, spike_thr, hold_bars, recover_frac):
    ind = indicators(df, report_hour, report_window_bars, spike_thr, hold_bars, recover_frac)

    bar_return = ind["bar_return"].to_numpy()
    range_pos = ind["range_pos"].to_numpy()
    in_window = ind["in_window"].to_numpy().astype(bool)

    open_ = df["open"].to_numpy()
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()

    dates = df.index.date

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_target = None
    entry_stop_low = None
    bars_in_trade = 0
    last_entry_date = None

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_now = False

            # (1) recuperacion parcial/total del desplazamiento
            if close[i] >= entry_target:
                exit_now = True
            # (2) tiempo maximo en la operacion
            if bars_in_trade >= hold_bars:
                exit_now = True
            # (3) el minimo de la barra de entrada es perforado al cierre
            if close[i] < entry_stop_low:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_target = None
                entry_stop_low = None
                bars_in_trade = 0
            continue

        if not in_window[i]:
            continue

        today = dates[i]
        if last_entry_date is not None and today == last_entry_date:
            continue

        if np.isnan(bar_return[i]) or np.isnan(range_pos[i]):
            continue

        cond_spike = bar_return[i] <= -spike_thr
        cond_absorbed = range_pos[i] >= 0.5

        if cond_spike and cond_absorbed:
            entries[i] = True
            in_position = True
            bars_in_trade = 0
            last_entry_date = today
            entry_target = open_[i] - (1.0 - recover_frac) * (open_[i] - close[i])
            entry_stop_low = low[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits