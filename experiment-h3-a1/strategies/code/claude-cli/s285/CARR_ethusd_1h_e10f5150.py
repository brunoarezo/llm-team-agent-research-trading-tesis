import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_hour": (16, 23, "int"),
    "friday_hour": (14, 22, "int"),
    "weekend_drop": (0.1, 2.0, "float"),
    "exit_hour": (8, 18, "int"),
    "take_pct": (0.3, 3.0, "float"),
}


def _weekend_return(df, friday_hour):
    idx = df.index
    dow = idx.dayofweek  # Monday=0 ... Sunday=6
    hour = idx.hour

    close = df["close"].to_numpy()
    n = len(df)

    # Última barra del viernes a friday_hour UTC (o la última disponible <= friday_hour)
    is_friday_ref = (dow == 4) & (hour == friday_hour)
    friday_ref_price = np.full(n, np.nan)
    last_ref = np.nan
    for i in range(n):
        if is_friday_ref[i]:
            last_ref = close[i]
        friday_ref_price[i] = last_ref

    weekend_ret = pd.Series(close, index=idx) / pd.Series(friday_ref_price, index=idx) - 1.0
    return weekend_ret


def indicators(df, entry_hour, friday_hour, weekend_drop, exit_hour, take_pct):
    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour

    weekend_ret = _weekend_return(df, friday_hour)

    is_sunday = pd.Series(dow == 6, index=idx)
    is_after_entry_hour = pd.Series(hour >= entry_hour, index=idx)
    is_monday = pd.Series(dow == 0, index=idx)
    is_exit_hour = pd.Series(hour == exit_hour, index=idx)

    out = pd.DataFrame(index=idx)
    out["weekend_return"] = weekend_ret
    out["is_sunday_after_entry_hour"] = (is_sunday & is_after_entry_hour).astype(float)
    out["is_monday_exit_hour"] = (is_monday & is_exit_hour).astype(float)
    return out


def generate_signals(df, entry_hour, friday_hour, weekend_drop, exit_hour, take_pct):
    idx = df.index
    n = len(df)
    close = df["close"].to_numpy()

    ind = indicators(df, entry_hour, friday_hour, weekend_drop, exit_hour, take_pct)
    weekend_ret = ind["weekend_return"].to_numpy()
    entry_window = ind["is_sunday_after_entry_hour"].to_numpy().astype(bool)
    monday_exit_hour = ind["is_monday_exit_hour"].to_numpy().astype(bool)

    entry_condition = entry_window & (weekend_ret <= -weekend_drop / 100.0)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if entry_condition[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
        else:
            take_hit = close[i] >= entry_price * (1.0 + take_pct / 100.0)
            forced_exit = monday_exit_hour[i]
            if take_hit or forced_exit:
                exits[i] = True
                in_position = False
                entry_price = np.nan

    entries = pd.Series(entries, index=idx)
    exits = pd.Series(exits, index=idx)
    return entries, exits