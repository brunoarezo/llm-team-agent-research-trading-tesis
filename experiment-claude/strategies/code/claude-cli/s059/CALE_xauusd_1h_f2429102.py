import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 23, "int"),
    "ret_min": (-0.02, 0.06, "float"),
    "hold_bars": (3, 40, "int"),
    "stop_atr": (0.5, 4.0, "float"),
    "atr_period": (7, 30, "int"),
}


def _prev_week_return(df):
    """
    Retorno de la ultima semana YA CERRADA (close del ultimo viernes
    disponible / close del viernes anterior - 1), asignado a cada barra
    mediante un merge_asof "backward" (allow_exact_matches=False) sobre el
    timestamp real en el que ese dato quedo confirmado: la ultima barra
    observada del viernes correspondiente. Ninguna barra puede recibir un
    valor calculado con informacion de timestamp posterior o igual al suyo.
    """
    idx = df.index
    is_friday = idx.dayofweek == 4
    friday_df = df.loc[is_friday, ["close"]].copy()
    if friday_df.empty:
        return pd.Series(np.nan, index=idx)

    friday_df["date"] = friday_df.index.date
    last_close_per_friday = friday_df.groupby("date")["close"].last()
    last_time_per_friday = friday_df.groupby("date").apply(lambda g: g.index[-1])

    weekly_ret = last_close_per_friday.pct_change()

    events = pd.DataFrame(
        {
            "timestamp": last_time_per_friday.values,
            "prev_week_return": weekly_ret.values,
        }
    ).sort_values("timestamp").reset_index(drop=True)

    left = pd.DataFrame({"timestamp": idx}).sort_values("timestamp")
    merged = pd.merge_asof(
        left,
        events,
        on="timestamp",
        direction="backward",
        allow_exact_matches=False,
    )
    merged = merged.set_index("timestamp").reindex(idx)
    return merged["prev_week_return"]


def indicators(df, hora_entrada, ret_min, hold_bars, stop_atr, atr_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_prev = atr.shift(1)

    prev_week_return = _prev_week_return(df)

    out = pd.DataFrame(index=df.index)
    out["hour"] = df.index.hour
    out["dayofweek"] = df.index.dayofweek
    out["atr"] = atr
    out["atr_prev"] = atr_prev
    out["prev_week_return"] = prev_week_return
    return out


def generate_signals(df, hora_entrada, ret_min, hold_bars, stop_atr, atr_period):
    ind = indicators(df, hora_entrada, ret_min, hold_bars, stop_atr, atr_period)

    is_monday_hour = (ind["dayofweek"] == 0) & (ind["hour"] == hora_entrada)
    strong_prev_week = ind["prev_week_return"] > ret_min

    entries = (is_monday_hour & strong_prev_week.fillna(False)).to_numpy()

    n = len(df)
    low_arr = df["low"].to_numpy()
    atr_prev_arr = ind["atr_prev"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_stop = low_arr[i] < stop_level
            hit_time = bars_held >= hold_bars
            if hit_stop or hit_time:
                exits_arr[i] = True
                in_position = False

        if not in_position and entries[i]:
            ref_atr = atr_prev_arr[i]
            if np.isnan(ref_atr):
                entries[i] = False
                continue
            in_position = True
            entry_idx = i
            stop_level = low_arr[i] - stop_atr * ref_atr

    entries_out = pd.Series(entries, index=df.index)
    exits_out = pd.Series(exits_arr, index=df.index)
    return entries_out, exits_out