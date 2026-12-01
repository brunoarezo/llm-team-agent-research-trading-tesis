import pandas as pd
import numpy as np

PARAM_SPACE = {
    "N": (10, 70, "int"),
    "k": (0.5, 2.5, "float"),
    "k_stop": (0.4, 2.0, "float"),
}


def _daily_stats(df, N):
    idx = df.index
    hours = idx.hour
    minutes = idx.minute
    dates = idx.normalize()

    in_window = (hours == 7)

    w_open = pd.Series(np.where(in_window, df["open"].values, np.nan), index=idx)
    w_close = pd.Series(np.where(in_window, df["close"].values, np.nan), index=idx)
    w_vol = pd.Series(np.where(in_window, df["volume"].values, np.nan), index=idx)

    day_df = pd.DataFrame({"date": dates, "w_open": w_open, "w_close": w_close, "w_vol": w_vol})

    daily = day_df.groupby("date").agg(
        open_ref=("w_open", "first"),
        close_ref=("w_close", "last"),
        vol_sum=("w_vol", "sum"),
    )

    daily["hourly_return"] = daily["close_ref"] / daily["open_ref"] - 1.0
    # Solo se usan sesiones ESTRICTAMENTE anteriores (shift(1)) para fijar el umbral del dia actual.
    daily["hourly_std"] = daily["hourly_return"].rolling(N, min_periods=N).std().shift(1)
    daily["vol_median"] = daily["vol_sum"].rolling(N, min_periods=N).median().shift(1)

    return dates, daily


def indicators(df, N, k, k_stop):
    idx = df.index
    hours = idx.hour
    minutes = idx.minute
    window_end = (hours == 7) & (minutes == 45)

    dates, daily = _daily_stats(df, N)

    hourly_return_bar = daily["hourly_return"].reindex(dates).values
    hourly_std_bar = daily["hourly_std"].reindex(dates).values
    vol_sum_bar = daily["vol_sum"].reindex(dates).values
    vol_median_bar = daily["vol_median"].reindex(dates).values

    out = pd.DataFrame(index=idx)
    out["hourly_return"] = np.where(window_end, hourly_return_bar, np.nan)
    out["hourly_std"] = np.where(window_end, hourly_std_bar, np.nan)
    out["hourly_volume"] = np.where(window_end, vol_sum_bar, np.nan)
    out["hourly_volume_median"] = np.where(window_end, vol_median_bar, np.nan)
    out["entry_threshold"] = k * out["hourly_std"]
    return out


def generate_signals(df, N, k, k_stop):
    ind = indicators(df, N, k, k_stop)
    idx = df.index
    hours = idx.hour
    exit_time = (hours >= 9)
    window_end = ind["hourly_return"].notna().values

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    ret_arr = ind["hourly_return"].values
    std_arr = ind["hourly_std"].values
    vol_arr = ind["hourly_volume"].values
    volmed_arr = ind["hourly_volume_median"].values
    low_arr = df["low"].values
    close_arr = df["close"].values

    in_position = False
    stop_price = None

    n = len(df)
    for i in range(n):
        if in_position:
            if low_arr[i] <= stop_price:
                exits.iloc[i] = True
                in_position = False
            elif exit_time[i]:
                exits.iloc[i] = True
                in_position = False
        else:
            if window_end[i]:
                ret = ret_arr[i]
                std = std_arr[i]
                vol = vol_arr[i]
                vol_med = volmed_arr[i]
                if (
                    not np.isnan(ret)
                    and not np.isnan(std)
                    and std > 0
                    and not np.isnan(vol_med)
                    and ret < 0
                    and abs(ret) > k * std
                    and vol > vol_med
                ):
                    entries.iloc[i] = True
                    entry_price = close_arr[i]
                    stop_price = entry_price * (1.0 - k_stop * std)
                    in_position = True

    return entries, exits