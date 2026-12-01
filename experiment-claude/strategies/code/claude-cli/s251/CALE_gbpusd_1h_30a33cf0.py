import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (12, 20, "int"),
    "exit_hour": (4, 12, "int"),
    "min_ret": (-0.01, 0.01, "float"),
    "lookback_days": (3, 6, "int"),
}


def indicators(df, entry_hour, exit_hour, min_ret, lookback_days):
    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour

    is_friday_entry_hour = (dow == 4) & (hour == entry_hour)
    is_monday_exit_hour = (dow == 0) & (hour == exit_hour)

    # Retorno de la semana en curso hasta la barra actual (cerrada),
    # usando únicamente información ya conocida: precio de cierre actual
    # frente al cierre de aproximadamente lookback_days atrás.
    bars_per_day = 24
    lookback_bars = int(lookback_days * bars_per_day)
    week_ref_close = df["close"].shift(lookback_bars)
    week_return = (df["close"] - week_ref_close) / week_ref_close

    out = pd.DataFrame(index=idx)
    out["dow"] = dow
    out["hour"] = hour
    out["is_friday_entry_hour"] = is_friday_entry_hour.astype(int)
    out["is_monday_exit_hour"] = is_monday_exit_hour.astype(int)
    out["week_return"] = week_return
    return out


def generate_signals(df, entry_hour, exit_hour, min_ret, lookback_days):
    ind = indicators(df, entry_hour, exit_hour, min_ret, lookback_days)

    friday_slot = ind["is_friday_entry_hour"].astype(bool)
    monday_slot = ind["is_monday_exit_hour"].astype(bool)
    ret_ok = ind["week_return"] > min_ret

    entries = friday_slot & ret_ok.fillna(False)
    exits = monday_slot

    entries = entries.reindex(df.index, fill_value=False)
    exits = exits.reindex(df.index, fill_value=False)

    return entries, exits