import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (0, 23, "int"),
    "ventana": (1, 12, "int"),
    "umbral_desc": (0.2, 3.0, "float"),
    "hold_bars": (1, 48, "int"),
    "n": (5, 50, "int"),
}


def indicators(df, hora_ini, ventana, umbral_desc, hold_bars, n):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n, min_periods=n).mean()

    vol_median = volume.rolling(window=n, min_periods=n).median()

    # Media de cierres del día calendario anterior (causal): el día previo
    # está totalmente cerrado antes de que empiece la primera barra del día
    # actual, así que usarlo como referencia no incorpora información futura.
    dates = df.index.normalize()
    daily_mean = close.groupby(dates).mean()
    daily_mean_prev = daily_mean.shift(1)
    sat_ref_mean = dates.to_series(index=df.index).map(daily_mean_prev)

    descuento = close - sat_ref_mean
    descuento_en_atr = descuento / atr.replace(0, np.nan)

    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)
    hour = pd.Series(df.index.hour, index=df.index).astype(float)

    ind = pd.DataFrame(
        {
            "atr": atr,
            "vol_median": vol_median,
            "sat_ref_mean": sat_ref_mean,
            "descuento": descuento,
            "descuento_en_atr": descuento_en_atr,
            "dow": dow,
            "hour": hour,
        },
        index=df.index,
    )
    return ind


def generate_signals(df, hora_ini, ventana, umbral_desc, hold_bars, n):
    ind = indicators(df, hora_ini, ventana, umbral_desc, hold_bars, n)

    hour_arr = df.index.hour.values
    dow_arr = df.index.dayofweek.values  # Monday=0 ... Sunday=6

    ventana_hours = set((hora_ini + i) % 24 for i in range(ventana))
    hour_in_window = pd.Series(hour_arr, index=df.index).isin(ventana_hours)
    is_sunday = dow_arr == 6

    cond_price = ind["descuento_en_atr"] <= -umbral_desc
    cond_vol = df["volume"] < ind["vol_median"]

    valid = (
        ind["sat_ref_mean"].notna()
        & ind["atr"].notna()
        & ind["vol_median"].notna()
        & (ind["atr"] > 0)
    )

    entries = pd.Series(hour_in_window & is_sunday, index=df.index)
    entries = entries & cond_price & cond_vol & valid
    entries = entries.fillna(False)

    n_rows = len(df)
    exits = pd.Series(False, index=df.index)
    entry_positions = np.where(entries.values)[0]

    for pos in entry_positions:
        target = min(pos + hold_bars, n_rows - 1)

        forced = None
        search_limit = min(n_rows, pos + 24 * 3)
        for j in range(pos + 1, search_limit):
            if dow_arr[j] == 0 and hour_arr[j] == hora_ini:
                forced = j
                break
        if forced is None:
            forced = n_rows - 1

        exit_pos = min(target, forced)
        exit_pos = min(exit_pos, n_rows - 1)
        exits.iloc[exit_pos] = True

    return entries, exits