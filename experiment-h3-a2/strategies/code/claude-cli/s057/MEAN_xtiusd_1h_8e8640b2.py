import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_sesiones": (10, 60, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "h_barras": (4, 24, "int"),
    "m_salida": (1.0, 3.0, "float"),
    "vol_lookback": (24, 168, "int"),
}


def indicators(df, n_sesiones, z_entrada, h_barras, m_salida, vol_lookback):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    hour = df.index.hour
    date_grp = pd.Series(df.index.normalize().values, index=df.index)

    night_mask = pd.Series((hour >= 0) & (hour <= 6), index=df.index)
    night_ret_component = log_ret.where(night_mask, 0.0)

    cum_night = night_ret_component.groupby(date_grp).cumsum()

    is_hour6 = pd.Series(hour == 6, index=df.index)
    night_at_close = cum_night.where(is_hour6)
    night_return = night_at_close.groupby(date_grp).ffill()

    daily_night = night_return.groupby(date_grp).last()
    min_p = max(5, n_sesiones // 3)
    daily_std = daily_night.rolling(n_sesiones, min_periods=min_p).std()
    daily_std_prev = daily_std.shift(1)

    night_std = date_grp.map(daily_std_prev)
    night_std.index = df.index

    hourly_vol = log_ret.rolling(vol_lookback, min_periods=max(5, vol_lookback // 3)).std()

    z_night = night_return / night_std.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["night_return"] = night_return
    out["night_std"] = night_std
    out["z_night"] = z_night
    out["hourly_vol"] = hourly_vol
    return out


def generate_signals(df, n_sesiones, z_entrada, h_barras, m_salida, vol_lookback):
    ind = indicators(df, n_sesiones, z_entrada, h_barras, m_salida, vol_lookback)

    close = df["close"].values
    hour = df.index.hour
    n = len(df)

    entry_condition = (hour == 7) & (ind["night_return"] < (-z_entrada * ind["night_std"]))
    entry_condition = entry_condition.fillna(False).to_numpy()

    hourly_vol = ind["hourly_vol"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if entry_condition[i]:
                in_position = True
                entry_idx = i
                entry_price = close[i]
                entries[i] = True
        else:
            bars_held = i - entry_idx
            cur_vol = hourly_vol[i]
            ret_since_entry = np.log(close[i] / entry_price) if entry_price > 0 else 0.0
            take_profit = (not np.isnan(cur_vol)) and (ret_since_entry > m_salida * cur_vol)
            time_exit = bars_held >= h_barras
            if take_profit or time_exit:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits