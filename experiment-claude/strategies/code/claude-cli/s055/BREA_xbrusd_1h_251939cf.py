import pandas as pd
import numpy as np

PARAM_SPACE = {
    "or_bars": (2, 6, "int"),
    "max_or_atr": (0.5, 3.0, "float"),
    "atr_n": (7, 30, "int"),
    "hold_bars": (4, 16, "int"),
    "session_end_hour": (18, 23, "int"),
}


def _session_id(index):
    # Cada jornada arranca a las 07:00 UTC (apertura europea)
    return (index - pd.Timedelta(hours=7)).floor("D")


def indicators(df, or_bars, max_or_atr, atr_n, hold_bars, session_end_hour):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    sess = _session_id(df.index)
    hour = df.index.hour

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    is_euro_open = (hour >= 7) & (df.index.to_series().groupby(sess).cumcount() < or_bars) & (hour < 7 + or_bars)

    # marca de barra de rango de apertura: dentro de la ventana horaria fija 07:00 + or_bars
    or_window = pd.Series(is_euro_open, index=df.index)

    grp = high.groupby(sess)
    or_high_running = high.where(or_window).groupby(sess).cummax()
    or_low_running = low.where(or_window).groupby(sess).cummin()
    # propagar el último valor calculado dentro de la ventana hacia el resto de la jornada
    or_high = or_high_running.groupby(sess).ffill()
    or_low = or_low_running.groupby(sess).ffill()

    # el rango solo queda "cerrado" (disponible para operar) una vez pasada la ventana
    or_bar_count = df.index.to_series().groupby(sess).cumcount() + 1
    or_ready = or_bar_count > or_bars

    or_mid = (or_high + or_low) / 2.0
    or_range = or_high - or_low

    bars_since_session_start = df.index.to_series().groupby(sess).cumcount()

    out = pd.DataFrame(
        {
            "atr": atr,
            "or_high": or_high,
            "or_low": or_low,
            "or_mid": or_mid,
            "or_range": or_range,
            "or_ready": or_ready.astype(float),
            "bars_since_session_start": bars_since_session_start.astype(float),
            "hour": pd.Series(hour, index=df.index).astype(float),
        }
    )
    return out


def generate_signals(df, or_bars, max_or_atr, atr_n, hold_bars, session_end_hour):
    ind = indicators(df, or_bars, max_or_atr, atr_n, hold_bars, session_end_hour)
    close = df["close"]
    sess = _session_id(df.index)

    or_ready = ind["or_ready"] > 0.5
    or_high = ind["or_high"]
    or_low = ind["or_low"]
    or_mid = ind["or_mid"]
    or_range = ind["or_range"]
    atr = ind["atr"]
    hour = ind["hour"]

    valid_range = or_range < (max_or_atr * atr)
    breakout_raw = or_ready & valid_range & (close > or_high) & atr.notna() & or_high.notna()

    # solo una entrada por jornada: la primera barra que cumple la condición dentro de cada sesión
    breakout_df = pd.DataFrame({"sess": sess, "raw": breakout_raw})
    already_entered = breakout_df.groupby("sess")["raw"].cumsum()
    entries = breakout_raw & (already_entered == 1)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    or_mid_arr = or_mid.to_numpy()
    hour_arr = hour.to_numpy()
    sess_arr = sess.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    in_position = False
    entry_idx = -1
    entry_sess = None

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            session_changed = sess_arr[i] != entry_sess
            end_of_session = hour_arr[i] >= session_end_hour
            below_mid = (not np.isnan(or_mid_arr[i])) and close_arr[i] < or_mid_arr[i]
            hold_expired = bars_held >= hold_bars

            if session_changed or end_of_session or below_mid or hold_expired:
                exits_arr[i] = True
                in_position = False

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            entry_sess = sess_arr[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits