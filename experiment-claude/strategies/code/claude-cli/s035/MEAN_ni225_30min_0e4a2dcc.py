import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 30, "int"),
    "k_threshold": (0.3, 2.0, "float"),
    "recovery_mult": (0.1, 1.0, "float"),
    "stop_mult": (0.5, 2.5, "float"),
    "session_open_hour": (7, 11, "int"),
}


def _session_structure(df, session_open_hour):
    """Calcula la estructura de sesión de contado de Tokio de forma causal."""
    hours = pd.Series(df.index.hour, index=df.index)
    session_end_hour = session_open_hour + 6  # ventana fija de 6h (~9:00-15:00)

    in_session = (hours >= session_open_hour) & (hours < session_end_hour)

    prev_in_session = in_session.shift(1, fill_value=False)
    session_start = in_session & (~prev_in_session)
    session_id = session_start.cumsum()

    session_bar_idx = df.groupby(session_id).cumcount()
    session_bar_idx = session_bar_idx.where(in_session)

    return in_session, session_id, session_bar_idx, session_start


def indicators(df, atr_period, k_threshold, recovery_mult, stop_mult, session_open_hour):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    in_session, session_id, session_bar_idx, session_start = _session_structure(
        df, session_open_hour
    )

    night_close_raw = pd.Series(np.nan, index=df.index)
    night_close_raw[session_start] = prev_close[session_start]
    night_close = night_close_raw.groupby(session_id).ffill()
    night_close = night_close.where(in_session)

    min_low_first_two = low.groupby(session_id).transform(
        lambda s: s.rolling(2, min_periods=2).min()
    )
    min_low_first_two = min_low_first_two.where(in_session)

    midpoint = (high + low) / 2.0
    displacement = night_close - min_low_first_two

    recovery_level = night_close + recovery_mult * atr
    stop_distance = stop_mult * atr

    ind = pd.DataFrame(
        {
            "atr": atr,
            "in_session": in_session.astype(float),
            "session_bar_idx": session_bar_idx.astype(float),
            "night_close": night_close,
            "min_low_first_two": min_low_first_two,
            "midpoint": midpoint,
            "displacement": displacement,
            "recovery_level": recovery_level,
            "stop_distance": stop_distance,
        },
        index=df.index,
    )
    return ind


def generate_signals(df, atr_period, k_threshold, recovery_mult, stop_mult, session_open_hour):
    ind = indicators(df, atr_period, k_threshold, recovery_mult, stop_mult, session_open_hour)

    close = df["close"].to_numpy()
    atr = ind["atr"].to_numpy()
    in_session = ind["in_session"].to_numpy() > 0.5
    session_bar_idx = ind["session_bar_idx"].to_numpy()
    night_close = ind["night_close"].to_numpy()
    midpoint = ind["midpoint"].to_numpy()
    displacement = ind["displacement"].to_numpy()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            atr_i = atr[i]
            nc_i = night_close[i]

            recovered = (
                not np.isnan(atr_i)
                and not np.isnan(nc_i)
                and close[i] >= nc_i + recovery_mult * atr_i
            )
            stopped = (
                not np.isnan(entry_atr)
                and close[i] <= entry_price - stop_mult * entry_atr
            )
            is_last_session_bar = in_session[i] and (
                i == n - 1 or not in_session[i + 1]
            )

            if recovered or stopped or is_last_session_bar:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
            continue

        if in_session[i] and session_bar_idx[i] == 1:
            disp_i = displacement[i]
            atr_i = atr[i]
            if (
                not np.isnan(disp_i)
                and not np.isnan(atr_i)
                and disp_i > k_threshold * atr_i
                and close[i] > midpoint[i]
            ):
                entries.iloc[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr_i

    return entries, exits