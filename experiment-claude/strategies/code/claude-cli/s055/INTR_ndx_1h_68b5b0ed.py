import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_min_atr": (0.05, 1.0, "float"),
    "atr_n": (5, 30, "int"),
    "vol_lookback": (10, 60, "int"),
    "upper_third": (0.5, 0.9, "float"),
    "hour_bar": (9, 11, "int"),
}


def _first_hour_mask(df, hour_bar):
    return df.index.hour == hour_bar


def indicators(df, ret_min_atr, atr_n, vol_lookback, upper_third, hour_bar):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_return = close - open_
    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    is_first_hour = pd.Series(_first_hour_mask(df, hour_bar), index=df.index)

    day = df.index.normalize()
    first_hour_vol = volume.where(is_first_hour)

    def _median_same_hour(s):
        # mediana del volumen de esa misma barra horaria en los ultimos
        # vol_lookback dias, sin usar el propio dia actual ni datos futuros
        out = pd.Series(index=s.index, dtype=float)
        vals = s.values
        idx_pos = np.where(~np.isnan(vals))[0]
        for pos in idx_pos:
            start = max(0, np.searchsorted(idx_pos, pos) - vol_lookback)
            window_positions = idx_pos[start:np.searchsorted(idx_pos, pos)]
            if len(window_positions) > 0:
                out.iloc[pos] = np.median(vals[window_positions])
        return out

    median_vol_same_hour = _median_same_hour(first_hour_vol)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["ret_threshold"] = ret_min_atr * atr
    out["close_position"] = close_position
    out["is_first_hour"] = is_first_hour
    out["first_hour_volume"] = first_hour_vol
    out["median_vol_same_hour"] = median_vol_same_hour
    out["first_hour_low"] = low.where(is_first_hour)
    out["day"] = day
    return out


def generate_signals(df, ret_min_atr, atr_n, vol_lookback, upper_third, hour_bar):
    ind = indicators(df, ret_min_atr, atr_n, vol_lookback, upper_third, hour_bar)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_first_hour = ind["is_first_hour"].values
    bar_return = ind["bar_return"].values
    ret_threshold = ind["ret_threshold"].values
    close_position = ind["close_position"].values
    first_hour_vol = ind["first_hour_volume"].values
    median_vol = ind["median_vol_same_hour"].values
    first_hour_low = ind["first_hour_low"].values
    day_vals = ind["day"].values
    hours = df.index.hour.values
    close_vals = df["close"].values

    # condicion valida en la propia barra de la primera hora
    valid_signal_bar = (
        is_first_hour
        & (bar_return > ret_threshold)
        & (close_position >= 0.6666666)
        & (first_hour_vol > median_vol)
        & ~np.isnan(ret_threshold)
        & ~np.isnan(median_vol)
    )
    # umbral configurable del tercio superior: usar parametro upper_third
    valid_signal_bar = (
        is_first_hour
        & (bar_return > ret_threshold)
        & (close_position >= upper_third)
        & (first_hour_vol > median_vol)
        & ~np.isnan(ret_threshold)
        & ~np.isnan(median_vol)
    )

    entered_today = {}
    current_day_low = None
    current_day = None
    in_position = False

    for i in range(n):
        d = day_vals[i]
        if current_day != d:
            current_day = d
            current_day_low = None
            in_position = in_position  # mantenido si venia arrastrado (no debería, sin overnight)

        # entrada: barra siguiente a la barra valida de la primera hora
        if i > 0 and valid_signal_bar[i - 1] and not entered_today.get(d, False) and not in_position:
            entries.iloc[i] = True
            entered_today[d] = True
            in_position = True
            current_day_low = first_hour_low[i - 1]

        if in_position:
            is_close_hour = hours[i] == 15  # 20:00 UTC aproximado tras hour_bar+? -> ver nota abajo
            stop_hit = current_day_low is not None and close_vals[i] < current_day_low
            if entries.iloc[i]:
                # no salir en la misma barra de entrada salvo stop
                if stop_hit:
                    exits.iloc[i] = True
                    in_position = False
                continue
            if stop_hit or is_close_hour:
                exits.iloc[i] = True
                in_position = False

    return entries, exits