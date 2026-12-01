import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "drop_k": (0.5, 3.0, "float"),
    "vol_win": (5, 40, "int"),
    "max_bars": (2, 20, "int"),
}


def _sessions_overnight_stats(df):
    idx = df.index
    hour = idx.hour
    minute = idx.minute

    is_close_bar = (hour == 22) & (minute == 0)
    is_pre_reopen_bar = (hour == 15) & (minute == 30)

    close = df["close"]
    volume = df["volume"]

    # Ultimo cierre de contado (22:00) conocido, propagado hacia adelante (causal).
    anchor_close = close.where(is_close_bar).ffill()

    # Volumen acumulado desde el ultimo cierre de contado (inclusive), causal.
    close_segment = is_close_bar.cumsum()
    overnight_volume_running = volume.groupby(close_segment).cumsum()

    ret_overnight = pd.Series(np.nan, index=idx)
    overnight_volume = pd.Series(np.nan, index=idx)

    valid_pre = is_pre_reopen_bar & anchor_close.notna() & (anchor_close != 0)
    ret_overnight[valid_pre] = close[valid_pre] / anchor_close[valid_pre] - 1.0
    overnight_volume[valid_pre] = overnight_volume_running[valid_pre]

    return anchor_close, ret_overnight, overnight_volume, is_close_bar, is_pre_reopen_bar


def _historical_stat(series_sparse, index, vol_win, stat):
    # series_sparse solo tiene valores en las barras de las 15:30 (resto NaN).
    compact = series_sparse.dropna()
    min_periods = max(3, vol_win // 2)
    if stat == "std":
        hist = compact.rolling(vol_win, min_periods=min_periods).std()
    else:
        hist = compact.rolling(vol_win, min_periods=min_periods).median()
    # shift(1): usa solo sesiones estrictamente anteriores a la actual (causal).
    hist = hist.shift(1)
    return hist.reindex(index).ffill()


def indicators(df, drop_k, vol_win, max_bars):
    anchor_close, ret_overnight, overnight_volume, is_close_bar, is_pre_reopen_bar = (
        _sessions_overnight_stats(df)
    )

    sigma_overnight = _historical_stat(ret_overnight, df.index, vol_win, "std")
    vol_median = _historical_stat(overnight_volume, df.index, vol_win, "median")

    out = pd.DataFrame(index=df.index)
    out["anchor_close"] = anchor_close
    out["ret_overnight"] = ret_overnight.ffill()
    out["sigma_overnight"] = sigma_overnight
    out["overnight_volume"] = overnight_volume.ffill()
    out["vol_median"] = vol_median
    out["drop_threshold"] = -drop_k * sigma_overnight
    out["bars_to_time_stop"] = float(max_bars)
    return out


def generate_signals(df, drop_k, vol_win, max_bars):
    anchor_close, ret_overnight, overnight_volume, is_close_bar, is_pre_reopen_bar = (
        _sessions_overnight_stats(df)
    )

    sigma_overnight = _historical_stat(ret_overnight, df.index, vol_win, "std")
    vol_median = _historical_stat(overnight_volume, df.index, vol_win, "median")

    drop_ok = ret_overnight < (-drop_k * sigma_overnight)
    vol_ok = overnight_volume < vol_median

    entries = (
        is_pre_reopen_bar
        & drop_ok.fillna(False)
        & vol_ok.fillna(False)
        & sigma_overnight.notna()
        & vol_median.notna()
    )
    entries = entries.fillna(False).astype(bool)

    close = df["close"]
    anchor_close_ffill = anchor_close.ffill()
    price_recovered = (close >= anchor_close_ffill).fillna(False)

    entry_group = entries.cumsum()
    bars_since_entry = entries.groupby(entry_group).cumcount()
    time_stop = (entry_group > 0) & (bars_since_entry >= max_bars)

    exits = (is_close_bar | price_recovered | time_stop).fillna(False).astype(bool)

    return entries, exits