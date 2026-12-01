import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_window": (15, 120, "int"),
    "vol_pct": (40, 90, "float"),
    "max_hold": (6, 40, "int"),
    "stop_bars": (3, 20, "int"),
}


def _prior_week_high(df):
    # Máximo de la semana natural anterior, usando solo barras ya cerradas.
    week_id = df.index.to_period("W")
    week_high = df["high"].groupby(week_id).max()
    # El máximo de la semana actual (en curso) no debe usarse: lo desplazamos
    # al mapear cada barra a la semana PREVIA a la suya.
    prev_week_high_by_week = week_high.shift(1)
    mapped = week_id.map(prev_week_high_by_week)
    return pd.Series(mapped, index=df.index)


def indicators(df, vol_window, vol_pct, max_hold, stop_bars):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_window).std()
    vol_threshold = realized_vol.rolling(250, min_periods=50).quantile(vol_pct / 100.0)
    prior_week_high = _prior_week_high(df)
    rolling_min_stop = df["low"].rolling(stop_bars).min()

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_threshold"] = vol_threshold
    out["prior_week_high"] = prior_week_high
    out["rolling_min_stop"] = rolling_min_stop
    out["low_vol_regime"] = (realized_vol < vol_threshold).astype(float)
    out["breakout"] = (close > prior_week_high).astype(float)
    return out


def generate_signals(df, vol_window, vol_pct, max_hold, stop_bars):
    close = df["close"]
    ind = indicators(df, vol_window, vol_pct, max_hold, stop_bars)

    entry_raw = (close > ind["prior_week_high"]) & (ind["realized_vol"] < ind["vol_threshold"])
    entry_raw = entry_raw.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(len(df)):
        if in_position:
            bars_held += 1
            stop_level = ind["rolling_min_stop"].iloc[i]
            stop_hit = (not np.isnan(stop_level)) and (close.iloc[i] < stop_level)
            time_exit = bars_held >= max_hold
            if stop_hit or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if entry_raw.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits