import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (60, 200, "int"),
    "k": (0.1, 1.2, "float"),
    "window_hours": (4, 14, "int"),
    "hold_bars": (4, 20, "int"),
}


def indicators(df, vol_window, k, window_hours, hold_bars):
    close = df["close"]

    # Volatilidad horaria reciente (usa solo barras cerradas hasta la actual)
    ret1h = close.pct_change()
    sigma = ret1h.rolling(int(vol_window), min_periods=int(vol_window)).std()

    dow = df.index.dayofweek
    hour = df.index.hour
    fri_sig_hour = 20  # cierre de sesión americana del viernes (UTC)
    ref_hour = (fri_sig_hour - int(window_hours)) % 24

    is_friday = pd.Series(dow == 4, index=df.index)
    mask_ref = is_friday & pd.Series(hour == ref_hour, index=df.index)
    mask_sig = is_friday & pd.Series(hour == fri_sig_hour, index=df.index)

    # close de referencia del viernes (hora ref_hour), propagado hacia adelante
    # (ffill solo usa información pasada, nunca futura)
    close_ref = close.where(mask_ref).ffill()

    ret_fri_all = close / close_ref - 1.0
    ret_fri = ret_fri_all.where(mask_sig)

    threshold = -float(k) * sigma * np.sqrt(float(window_hours))

    out = pd.DataFrame(index=df.index)
    out["ret1h"] = ret1h
    out["sigma"] = sigma
    out["close_ref"] = close_ref
    out["ret_fri"] = ret_fri
    out["threshold"] = threshold
    return out


def generate_signals(df, vol_window, k, window_hours, hold_bars):
    ind = indicators(df, vol_window, k, window_hours, hold_bars)
    close = df["close"]

    dow = df.index.dayofweek
    hour = df.index.hour
    fri_sig_hour = 20
    is_friday = pd.Series(dow == 4, index=df.index)
    mask_sig = is_friday & pd.Series(hour == fri_sig_hour, index=df.index)

    valid = ind["ret_fri"].notna() & ind["threshold"].notna() & ind["sigma"].notna() & mask_sig
    raw_signal = valid & (ind["ret_fri"] < ind["threshold"])

    # La entrada ocurre en la barra siguiente a la barra de las 20h del viernes
    # (información ya cerrada al momento de decidir)
    entries = raw_signal.shift(1).fillna(False).astype(bool)

    idx_arr = np.arange(len(df))
    entry_idx_only = pd.Series(np.where(entries.values, idx_arr, np.nan), index=df.index)
    last_entry_idx = entry_idx_only.ffill()

    has_trade = last_entry_idx.notna()
    bars_since_entry = pd.Series(
        np.where(has_trade, idx_arr - last_entry_idx.values, np.nan), index=df.index
    )

    hold_n = int(hold_bars)
    window_mask = has_trade & (bars_since_entry >= 0) & (bars_since_entry <= hold_n - 1)

    close_ref_now = ind["close_ref"]
    recovery_cond = window_mask & close_ref_now.notna() & (close >= close_ref_now)

    group_key = last_entry_idx.where(has_trade, other=-1.0)
    cum_recovery = recovery_cond.astype(int).groupby(group_key).cumsum()
    first_recovery = recovery_cond & (cum_recovery == 1)

    time_exit = window_mask & (bars_since_entry == hold_n - 1)

    exits = (time_exit | first_recovery).fillna(False).astype(bool)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits