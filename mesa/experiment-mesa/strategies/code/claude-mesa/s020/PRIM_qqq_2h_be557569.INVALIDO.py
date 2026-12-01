import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lag_mult": (0.2, 2.5, "float"),
    "tgt_mult": (0.4, 3.0, "float"),
    "stop_mult": (1.0, 5.0, "float"),
}

BAR_MOVE = 0.004663
BROKER_DECISION_HOUR = 20
BROKER_SESSION_CLOSE_HOUR = 22
BROKER_HOURS_FOR_MP = (16, 18)


def indicators(df, lag_mult, tgt_mult, stop_mult):
    broker_hour = (df.index.hour + 7) % 24

    typical = (df["high"] + df["low"] + df["close"]) / 3.0

    is_mp_bar = pd.Series(np.isin(broker_hour, BROKER_HOURS_FOR_MP), index=df.index)
    mp_component = typical.where(is_mp_bar)

    session_date = pd.Series(df.index.date, index=df.index)

    mp = (
        mp_component.groupby(session_date)
        .apply(lambda s: s.expanding().mean())
    )
    mp.index = df.index

    is_decision_bar = broker_hour == BROKER_DECISION_HOUR
    is_exit_hour_bar = broker_hour == BROKER_SESSION_CLOSE_HOUR

    threshold = mp * (1 - lag_mult * BAR_MOVE)

    out = pd.DataFrame(index=df.index)
    out["broker_hour"] = broker_hour
    out["typical_price"] = typical
    out["mp_ref"] = mp
    out["entry_threshold"] = threshold
    out["is_decision_bar"] = is_decision_bar
    out["is_session_close_bar"] = is_exit_hour_bar
    out["close"] = df["close"]
    out["tgt_mult_val"] = tgt_mult
    out["stop_mult_val"] = stop_mult

    return out


def generate_signals(df, lag_mult, tgt_mult, stop_mult):
    ind = indicators(df, lag_mult, tgt_mult, stop_mult)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    broker_hour = ind["broker_hour"].values
    is_decision_bar = ind["is_decision_bar"].values
    is_session_close_bar = ind["is_session_close_bar"].values
    threshold = ind["entry_threshold"].values
    mp_ref = ind["mp_ref"].values

    session_date = pd.Series(df.index.date, index=df.index).values

    in_position = False
    entry_price = 0.0
    entered_session = None

    for i in range(n):
        if in_position:
            exit_now = False

            if close[i] >= entry_price * (1 + tgt_mult * BAR_MOVE):
                exit_now = True
            elif close[i] <= entry_price * (1 - stop_mult * BAR_MOVE):
                exit_now = True
            elif is_session_close_bar[i]:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_price = 0.0
                entered_session = None
            continue

        if (
            is_decision_bar[i]
            and not np.isnan(mp_ref[i])
            and not np.isnan(threshold[i])
            and close[i] <= threshold[i]
            and entered_session != session_date[i]
        ):
            entries.iloc[i] = True
            in_position = True
            entry_price = close[i]
            entered_session = session_date[i]

    return entries, exits