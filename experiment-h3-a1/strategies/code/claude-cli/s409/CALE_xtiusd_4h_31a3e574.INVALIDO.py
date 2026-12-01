import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_objetivo": (0, 4, "int"),
    "umbral_atr": (0.2, 3.0, "float"),
    "atr_n": (5, 40, "int"),
    "ma_n": (10, 150, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, dia_objetivo, umbral_atr, atr_n, ma_n, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n).mean()
    ma = close.rolling(ma_n).mean()

    iso = df.index.isocalendar()
    week_id = pd.Series(iso["year"].values * 100 + iso["week"].values, index=df.index)

    new_week = week_id.ne(week_id.shift(1))
    # candidato: el cierre del último bar de la semana anterior (barra ya cerrada)
    candidate = close.shift(1).where(new_week)
    friday_close = candidate.ffill()

    run_high = high.groupby(week_id).cummax()
    run_low = low.groupby(week_id).cummin()
    weekly_range = run_high - run_low

    cum_chg = close - friday_close

    out = pd.DataFrame(
        {
            "atr": atr,
            "ma": ma,
            "friday_close": friday_close,
            "weekly_range": weekly_range,
            "cum_chg": cum_chg,
            "week_id": week_id,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_objetivo, umbral_atr, atr_n, ma_n, hold_bars):
    ind = indicators(df, dia_objetivo, umbral_atr, atr_n, ma_n, hold_bars)

    # Todo lo que condiciona la entrada se evalúa con la última barra ya cerrada
    atr_prev = ind["atr"].shift(1)
    ma_prev = ind["ma"].shift(1)
    friday_close_prev = ind["friday_close"].shift(1)
    cum_chg_prev = ind["cum_chg"].shift(1)
    weekly_range_prev = ind["weekly_range"].shift(1)
    close_prev = df["close"].shift(1)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    new_day = dow.ne(dow.shift(1))
    first_bar_of_day = new_day & dow.eq(dia_objetivo)

    weak_start = cum_chg_prev < (-umbral_atr * atr_prev)
    below_ma = close_prev < ma_prev
    range_ok = weekly_range_prev <= (3.0 * atr_prev)

    valid = atr_prev.notna() & ma_prev.notna() & friday_close_prev.notna()

    entry_signal = (first_bar_of_day & weak_start & below_ma & range_ok & valid).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].values
    entry_vals = entry_signal.values
    friday_vals = ind["friday_close"].values

    in_position = False
    bars_in_trade = 0
    ref_friday_close = None

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                ref_friday_close = friday_vals[i]
        else:
            bars_in_trade += 1
            recovered = (ref_friday_close is not None) and (close_vals[i] >= ref_friday_close)
            timed_out = bars_in_trade >= hold_bars
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False

    return entries, exits