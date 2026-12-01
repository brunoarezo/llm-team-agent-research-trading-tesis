import pandas as pd
import numpy as np

PARAM_SPACE = {
    "desplaz_atr": (1.0, 2.5, "float"),
    "rec_frac": (0.3, 0.9, "float"),
    "hold_bars": (2, 6, "int"),
    "stop_atr": (1.0, 3.5, "float"),
}


def indicators(df, desplaz_atr, rec_frac, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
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
    atr = tr.rolling(14, min_periods=14).mean()

    bar_range = (high - low).replace(0, np.nan)
    bar_return = close - open_
    abs_return = bar_return.abs()

    # Volumen de tics máximo del día HASTA ese momento (expanding dentro del día,
    # sin usar información futura: cada fila solo ve volumen propio y días previos
    # completos acumulados hasta la barra anterior).
    day_key = df.index.normalize() if hasattr(df.index, "normalize") else pd.Series(df.index).dt.normalize()
    day_key = pd.Series(day_key, index=df.index)
    vol_cummax_intraday = volume.groupby(day_key).cummax()

    is_vol_max_so_far = volume >= vol_cummax_intraday
    disp_threshold = desplaz_atr * atr
    is_displacement = is_vol_max_so_far & (abs_return > disp_threshold)

    close_position_in_range = (close - low) / bar_range
    is_bearish = bar_return < 0
    is_lower_third = close_position_in_range <= (1.0 / 3.0)

    displacement_signal = is_displacement & is_bearish & is_lower_third

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return"] = bar_return
    out["abs_return"] = abs_return
    out["disp_threshold"] = disp_threshold
    out["vol_cummax_intraday"] = vol_cummax_intraday
    out["is_vol_max_so_far"] = is_vol_max_so_far.astype(float)
    out["close_position_in_range"] = close_position_in_range
    out["displacement_signal"] = displacement_signal.astype(float)
    out["bar_low"] = low
    out["bar_high"] = high
    out["bar_range"] = bar_range
    return out


def generate_signals(df, desplaz_atr, rec_frac, hold_bars, stop_atr):
    ind = indicators(df, desplaz_atr, rec_frac, hold_bars, stop_atr)

    close = df["close"]
    n = len(df)

    displacement_signal = ind["displacement_signal"].fillna(0).astype(bool).to_numpy()
    disp_low = ind["bar_low"].to_numpy()
    disp_range = ind["bar_range"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    close_vals = close.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    disp_low_level = np.nan
    disp_range_level = np.nan
    atr_at_entry = np.nan

    for i in range(n):
        if not in_position:
            # La entrada se decide en la barra i usando la señal de desplazamiento
            # confirmada en la barra i-1 (ya cerrada).
            if i >= 1 and displacement_signal[i - 1]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                disp_low_level = disp_low[i - 1]
                disp_range_level = disp_range[i - 1]
                atr_at_entry = atr_vals[i - 1]
        else:
            bars_held = i - entry_idx
            exit_now = False

            if not np.isnan(disp_range_level):
                recovery_price = disp_low_level + rec_frac * disp_range_level
                if close_vals[i] >= recovery_price:
                    exit_now = True

            if not np.isnan(atr_at_entry):
                stop_price = entry_price - stop_atr * atr_at_entry
                if close_vals[i] <= stop_price:
                    exit_now = True

            if bars_held >= hold_bars:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                disp_low_level = np.nan
                disp_range_level = np.nan
                atr_at_entry = np.nan

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s