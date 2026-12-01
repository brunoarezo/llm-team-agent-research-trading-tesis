import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_corte": (18, 23, "int"),
    "k_sigma": (0.5, 3.0, "float"),
    "vol_n": (10, 60, "int"),
    "hold_bars": (2, 12, "int"),
    "profit_sigma": (0.3, 2.5, "float"),
}


def _rolling_std(returns, vol_n):
    return returns.rolling(vol_n, min_periods=vol_n).std()


def _median_hour_volume(volume, hour_mask, lookback_days=20):
    # Para cada barra de la hora de corte, mediana del volumen de esa misma
    # hora en los ultimos `lookback_days` dias habiles anteriores (sin mirar
    # el dato actual ni el futuro).
    result = pd.Series(np.nan, index=volume.index)
    hour_vals = volume.where(hour_mask)
    hour_only = hour_vals.dropna()
    med = hour_only.rolling(lookback_days, min_periods=1).median().shift(1)
    result.loc[med.index] = med
    return result


def indicators(df, hora_corte, k_sigma, vol_n, hold_bars, profit_sigma):
    close = df["close"]
    volume = df["volume"]

    returns = close.pct_change()
    rolling_std = _rolling_std(returns, vol_n)

    hour_mask = df.index.hour == hora_corte
    hour_mask = pd.Series(hour_mask, index=df.index)

    median_hour_vol = _median_hour_volume(volume, hour_mask)

    out = pd.DataFrame(index=df.index)
    out["return_30m"] = returns
    out["rolling_std"] = rolling_std
    out["is_rollover_bar"] = hour_mask
    out["median_hour_volume"] = median_hour_vol
    out["z_return"] = returns / rolling_std.replace(0, np.nan)
    return out


def generate_signals(df, hora_corte, k_sigma, vol_n, hold_bars, profit_sigma):
    ind = indicators(df, hora_corte, k_sigma, vol_n, hold_bars, profit_sigma)
    close = df["close"]
    volume = df["volume"]
    n = len(df)

    is_rollover = ind["is_rollover_bar"].fillna(False)
    return_30m = ind["return_30m"]
    rolling_std = ind["rolling_std"]
    median_hour_vol = ind["median_hour_volume"]

    dislocation = return_30m < (-k_sigma * rolling_std)
    low_volume = volume < median_hour_vol

    valid = rolling_std.notna() & median_hour_vol.notna() & return_30m.notna()

    entry_condition = is_rollover & dislocation & low_volume & valid

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_price = np.nan
    entry_std = np.nan
    bars_since_entry = None

    entry_idx_positions = np.where(entry_condition.values)[0]
    entry_set = set(entry_idx_positions.tolist())

    in_position = False
    position_entry_price = np.nan
    position_entry_std = np.nan
    position_bar_count = 0

    for i in range(n):
        if in_position:
            position_bar_count += 1
            current_close = close.iloc[i]
            recovered = False
            if not math.isnan(position_entry_std) and position_entry_std > 0:
                if current_close >= position_entry_price + profit_sigma * position_entry_std:
                    recovered = True
            if position_bar_count >= hold_bars or recovered:
                exits.iloc[i] = True
                in_position = False
                position_entry_price = np.nan
                position_entry_std = np.nan
                position_bar_count = 0
            continue

        if i in entry_set:
            entries.iloc[i] = True
            in_position = True
            position_entry_price = close.iloc[i]
            position_entry_std = rolling_std.iloc[i]
            position_bar_count = 0

    return entries, exits