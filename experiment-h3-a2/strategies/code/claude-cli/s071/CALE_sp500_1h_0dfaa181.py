import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (5, 60, "int"),
    "hold_bars": (1, 20, "int"),
    "hora_corte": (8, 20, "int"),
    "buffer_breakout": (0.0, 0.01, "float"),
}


def indicators(df, ma_n, hold_bars, hora_corte, buffer_breakout):
    close = df["close"]
    high = df["high"]
    open_ = df["open"]

    week_period = df.index.to_period("W-SUN")
    week_open = open_.groupby(week_period).transform("first")
    cum_ret_semana = close / week_open - 1.0

    sma_close = close.rolling(window=ma_n, min_periods=ma_n).mean()

    day_key = df.index.normalize()
    day_high_cummax = high.groupby(day_key).cummax()
    nivel_breakout = day_high_cummax * (1.0 + buffer_breakout)

    is_friday = pd.Series(df.index.weekday == 4, index=df.index)
    en_ventana_corte = (is_friday & (df.index.hour == hora_corte)).astype(float)

    out = pd.DataFrame(
        {
            "week_open": week_open,
            "cum_ret_semana": cum_ret_semana,
            "sma_close": sma_close,
            "day_high_cummax": day_high_cummax,
            "nivel_breakout": nivel_breakout,
            "en_ventana_corte": en_ventana_corte,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ma_n, hold_bars, hora_corte, buffer_breakout):
    ind = indicators(df, ma_n, hold_bars, hora_corte, buffer_breakout)

    n = len(df)
    idx = df.index
    weekday_arr = idx.weekday.to_numpy()
    high_arr = df["high"].to_numpy()

    en_ventana = ind["en_ventana_corte"].to_numpy() > 0.5
    cum_ret_arr = ind["cum_ret_semana"].to_numpy()
    sma_arr = ind["sma_close"].to_numpy()
    close_arr = df["close"].to_numpy()
    breakout_arr = ind["nivel_breakout"].to_numpy()

    condicion_entrada = (
        en_ventana
        & (cum_ret_arr < 0.0)
        & (close_arr < sma_arr)
        & ~np.isnan(sma_arr)
        & ~np.isnan(cum_ret_arr)
        & ~np.isnan(breakout_arr)
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(condicion_entrada)[0]
    last_exit_pos = -1

    for pos in entry_positions:
        if pos <= last_exit_pos:
            continue

        nivel_ref = breakout_arr[pos]

        monday_pos = None
        search_pos = pos + 1
        while search_pos < n:
            if weekday_arr[search_pos] == 0:
                monday_pos = search_pos
                break
            search_pos += 1

        if monday_pos is None:
            continue

        planned_exit_pos = min(monday_pos + hold_bars - 1, n - 1)

        final_exit_pos = planned_exit_pos
        for j in range(monday_pos, planned_exit_pos + 1):
            if high_arr[j] > nivel_ref:
                final_exit_pos = j
                break

        entries.iloc[pos] = True
        exits.iloc[final_exit_pos] = True
        last_exit_pos = final_exit_pos

    return entries, exits