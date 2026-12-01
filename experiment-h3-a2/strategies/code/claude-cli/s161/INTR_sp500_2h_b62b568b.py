import numpy as np
import pandas as pd

PARAM_SPACE = {
    "us_open_h": (10, 16, "int"),
    "z_in": (0.2, 2.5, "float"),
    "vol_n": (10, 60, "int"),
    "pct_vol": (0.3, 0.9, "float"),
    "hold_bars": (1, 8, "int"),
}


def _rolling_percentile_rank(series, window):
    # Percentil causal: para cada barra, posicion del valor actual dentro de
    # la propia ventana de las 'window' barras anteriores (incluida ella misma).
    def _func(x):
        return np.mean(x <= x[-1])

    return series.rolling(window, min_periods=window).apply(_func, raw=True)


def _session_structure(df, us_open_h):
    # Identifica, para cada sesion (dia calendario), la primera barra que
    # abre en o despues de us_open_h (la "barra de apertura" del contado US),
    # y el cierre de la ultima barra de la sesion previa.
    day = pd.Series(df.index.normalize(), index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    prev_day = day.shift(1)
    prev_hour = hour.shift(1)

    is_open_bar = (hour >= us_open_h) & ((day != prev_day) | (prev_hour < us_open_h))

    first_bar_mask = day.ne(prev_day)
    prev_day_last_close_raw = df["close"].shift(1).where(first_bar_mask)
    prev_day_last_close = prev_day_last_close_raw.groupby(day).transform(
        lambda s: s.ffill()
    )

    last_pre_open_close = df["close"].shift(1)

    return is_open_bar, last_pre_open_close, prev_day_last_close


def indicators(df, us_open_h, z_in, vol_n, pct_vol, hold_bars):
    is_open_bar, last_pre_open_close, prev_day_last_close = _session_structure(
        df, us_open_h
    )

    ret_eu_full = last_pre_open_close / prev_day_last_close - 1.0

    open_idx = df.index[is_open_bar]
    ret_eu_compact = ret_eu_full.loc[open_idx]
    std_compact = ret_eu_compact.rolling(vol_n, min_periods=vol_n).std().shift(1)
    std_compact = std_compact.replace(0.0, np.nan)
    z_eu_compact = ret_eu_compact / std_compact

    z_eu_full = pd.Series(np.nan, index=df.index)
    z_eu_full.loc[open_idx] = z_eu_compact

    open_bar_ret = df["close"] / df["open"] - 1.0

    bar_returns = df["close"].pct_change()
    vol_recent = bar_returns.rolling(vol_n, min_periods=vol_n).std()
    vol_percentile_rank = _rolling_percentile_rank(vol_recent, 250)

    out = pd.DataFrame(index=df.index)
    out["ret_eu"] = ret_eu_full
    out["z_eu"] = z_eu_full
    out["open_bar_ret"] = open_bar_ret
    out["vol_recent"] = vol_recent
    out["vol_percentile_rank"] = vol_percentile_rank
    out["is_open_bar"] = is_open_bar.astype(float)
    return out


def generate_signals(df, us_open_h, z_in, vol_n, pct_vol, hold_bars):
    ind = indicators(df, us_open_h, z_in, vol_n, pct_vol, hold_bars)

    is_open_bar = ind["is_open_bar"] > 0.5
    cond_a = ind["z_eu"] > z_in
    cond_b = df["close"] > df["open"]
    cond_c = ind["vol_percentile_rank"] < pct_vol

    entries = (is_open_bar & cond_a & cond_b & cond_c).fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    entries_arr = entries.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    positions = np.where(entries_arr)[0]
    for i in positions:
        entry_low = low[i]
        ref_close = close[i - 1] if i - 1 >= 0 else np.nan
        for o in range(1, int(hold_bars) + 1):
            j = i + o
            if j >= n:
                break
            stop_hit = low[j] <= entry_low
            breakdown_hit = (not np.isnan(ref_close)) and (close[j] < ref_close)
            timeout_hit = o == int(hold_bars)
            if stop_hit or breakdown_hit or timeout_hit:
                exits_arr[j] = True
                break

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits