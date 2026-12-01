import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_dias": (10, 60, "int"),
    "comp_ratio": (0.3, 1.2, "float"),
    "buffer_atr": (0.0, 1.0, "float"),
    "target_mult": (0.5, 3.0, "float"),
}


def indicators(df, n_dias, comp_ratio, buffer_atr, target_mult):
    idx = df.index
    hour = idx.hour

    is_asian = pd.Series(hour < 7, index=idx)
    is_post_asian = pd.Series((hour >= 7) & (hour < 21), index=idx)
    date_key = pd.Series(idx.date, index=idx)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Rango asiático corriendo (00:00-07:00 hora servidor), propagado hacia
    # adelante dentro del mismo día una vez cerrada la ventana asiática.
    asian_high_masked = high.where(is_asian)
    asian_low_masked = low.where(is_asian)

    asian_high = asian_high_masked.groupby(date_key).cummax()
    asian_high = asian_high.groupby(date_key).ffill()
    asian_low = asian_low_masked.groupby(date_key).cummin()
    asian_low = asian_low.groupby(date_key).ffill()

    asian_width = asian_high - asian_low

    # Ancho final del rango asiático por sesión (un valor por día) y mediana
    # histórica calculada SOLO con sesiones anteriores (shift(1) a nivel diario).
    daily_width = asian_width.groupby(date_key).last()
    min_p = max(3, n_dias // 3)
    median_width_hist = daily_width.rolling(window=n_dias, min_periods=min_p).median()
    median_width_prev_daily = median_width_hist.shift(1)
    median_width_prev = date_key.map(median_width_prev_daily)

    width_ratio = asian_width / median_width_prev

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=14, min_periods=14).mean()

    breakout_level = asian_high + buffer_atr * atr
    fail_level = asian_high - buffer_atr * atr
    target_level = asian_high + target_mult * asian_width

    out = pd.DataFrame(
        {
            "asian_high": asian_high,
            "asian_low": asian_low,
            "asian_width": asian_width,
            "median_width_prev": median_width_prev,
            "width_ratio": width_ratio,
            "atr": atr,
            "breakout_level": breakout_level,
            "fail_level": fail_level,
            "target_level": target_level,
            "is_post_asian": is_post_asian.astype(float),
        },
        index=idx,
    )
    return out


def generate_signals(df, n_dias, comp_ratio, buffer_atr, target_mult):
    ind = indicators(df, n_dias, comp_ratio, buffer_atr, target_mult)
    idx = df.index
    n = len(df)

    entries = pd.Series(False, index=idx)
    exits = pd.Series(False, index=idx)

    hour = idx.hour
    minute = idx.minute
    is_post_asian = ind["is_post_asian"].values.astype(bool)
    is_close_bar = (hour == 20) & (minute == 30)  # última barra de 30min antes de las 21:00
    dates = idx.date

    close = df["close"].values
    high = df["high"].values

    width_ratio = ind["width_ratio"].values
    breakout_level = ind["breakout_level"].values
    fail_level = ind["fail_level"].values
    target_level = ind["target_level"].values

    in_position = False
    entered_today_date = None
    cur_fail_level = np.nan
    cur_target_level = np.nan
    just_entered = False

    for i in range(n):
        d = dates[i]

        if in_position and not just_entered:
            exit_now = False
            if is_close_bar[i]:
                exit_now = True
            elif not np.isnan(cur_fail_level) and close[i] < cur_fail_level:
                exit_now = True
            elif not np.isnan(cur_target_level) and high[i] >= cur_target_level:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False

        just_entered = False

        if not in_position and entered_today_date != d and is_post_asian[i]:
            wr = width_ratio[i]
            bl = breakout_level[i]
            if not np.isnan(wr) and wr < comp_ratio and not np.isnan(bl) and close[i] > bl:
                entries.iloc[i] = True
                in_position = True
                entered_today_date = d
                cur_fail_level = fail_level[i]
                cur_target_level = target_level[i]
                just_entered = True

    return entries, exits