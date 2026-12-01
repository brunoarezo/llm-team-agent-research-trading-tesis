import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_umbral": (0.005, 0.04, "float"),
    "ma_len": (5, 40, "int"),
    "hold_bars": (2, 15, "int"),
    "gap_recup": (0.2, 0.9, "float"),
    "sl_pct": (0.01, 0.08, "float"),
}


def _week_id(index):
    iso = index.isocalendar()
    return iso["year"].astype(str) + "-W" + iso["week"].astype(str)


def indicators(df, gap_umbral, ma_len, hold_bars, gap_recup, sl_pct):
    close = df["close"]
    week = _week_id(df.index)
    week_changed = week.ne(week.shift(1))
    week_changed.iloc[0] = True

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    # close de la última barra de la semana previa (viernes),
    # disponible en la primera barra de la semana actual (lunes)
    prev_week_close = close.shift(1).where(week_changed).ffill()
    prev_week_ma = ma.shift(1).where(week_changed).ffill()

    # gap solo calculado en la primera barra de la semana; NaN el resto
    gap = pd.Series(np.nan, index=df.index)
    gap[week_changed] = close[week_changed] / prev_week_close[week_changed] - 1.0

    below_ma = prev_week_ma.notna() & (prev_week_close < prev_week_ma)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["prev_week_close"] = prev_week_close
    out["gap"] = gap
    out["below_ma"] = below_ma.astype(float)
    out["week_changed"] = week_changed.astype(float)
    return out


def generate_signals(df, gap_umbral, ma_len, hold_bars, gap_recup, sl_pct):
    ind = indicators(df, gap_umbral, ma_len, hold_bars, gap_recup, sl_pct)
    close = df["close"]

    gap_first_bar = ind["gap"]
    below_ma_first_bar = ind["below_ma"].astype(bool)
    week_changed = ind["week_changed"].astype(bool)

    # condición evaluada en la barra del lunes (primera de la semana)
    setup = week_changed & (gap_first_bar < -gap_umbral) & below_ma_first_bar

    # se entra en la barra siguiente a la señal (apertura de la barra posterior al lunes)
    entries = setup.shift(1).fillna(False)

    # datos de referencia congelados en el momento de la entrada
    entry_gap = gap_first_bar.shift(1)
    entry_prev_close = ind["prev_week_close"].shift(1)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    gap_arr = entry_gap.to_numpy()
    prev_close_arr = entry_prev_close.to_numpy()

    exits = np.zeros(n, dtype=bool)

    in_pos = False
    bars_in = 0
    entry_price = np.nan
    ref_gap = np.nan
    ref_prev_close = np.nan

    for i in range(n):
        if in_pos:
            bars_in += 1
            ret_open = close_arr[i] / entry_price - 1.0
            recup_level = ref_prev_close * (1.0 - (1.0 - gap_recup) * abs(ref_gap))
            hit_recup = close_arr[i] >= recup_level
            hit_sl = ret_open < -sl_pct
            hit_time = bars_in >= hold_bars

            if hit_recup or hit_sl or hit_time:
                exits[i] = True
                in_pos = False

        if (not in_pos) and entries_arr[i]:
            in_pos = True
            bars_in = 0
            entry_price = close_arr[i]
            ref_gap = gap_arr[i]
            ref_prev_close = prev_close_arr[i]

    exits = pd.Series(exits, index=df.index)
    entries = entries.fillna(False)

    return entries, exits