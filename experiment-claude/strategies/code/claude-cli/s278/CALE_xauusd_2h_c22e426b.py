import pandas as pd
import numpy as np

PARAM_SPACE = {
    "frac_rango": (0.2, 0.8, "float"),
    "vol_max": (1.0, 4.0, "float"),
    "hold_bars": (4, 40, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}

_ATR_PERIOD = 24
_MEDIAN_WINDOW = 26


def _compute_atr(df, period=_ATR_PERIOD):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(period, min_periods=period).mean()
    return atr


def _prev_week_stats(df):
    # Agrupa por semana calendario (no solapada, cronologica) y desplaza
    # una posicion para que cada barra de la semana actual reciba solo
    # datos de la semana previa YA CERRADA.
    week_period = df.index.to_period("W")

    grp = df.groupby(week_period)
    weekly_high = grp["high"].max()
    weekly_low = grp["low"].min()
    weekly_close = grp["close"].last()
    weekly_range = weekly_high - weekly_low
    weekly_range_median26 = weekly_range.rolling(
        _MEDIAN_WINDOW, min_periods=13
    ).median()

    prev_high = weekly_high.shift(1)
    prev_low = weekly_low.shift(1)
    prev_close = weekly_close.shift(1)
    prev_range = prev_high - prev_low
    prev_range_median26 = weekly_range_median26.shift(1)

    def _map(series):
        return pd.Series(series.reindex(week_period).values, index=df.index)

    return {
        "prev_high": _map(prev_high),
        "prev_low": _map(prev_low),
        "prev_close": _map(prev_close),
        "prev_range": _map(prev_range),
        "prev_range_median26": _map(prev_range_median26),
    }


def indicators(df, frac_rango, vol_max, hold_bars, stop_atr):
    stats = _prev_week_stats(df)
    prev_high = stats["prev_high"]
    prev_low = stats["prev_low"]
    prev_close = stats["prev_close"]
    prev_range = stats["prev_range"]
    prev_range_median26 = stats["prev_range_median26"]

    mid_threshold = prev_low + frac_rango * (prev_high - prev_low)
    vol_ratio = prev_range / prev_range_median26
    atr = _compute_atr(df, _ATR_PERIOD)
    stop_reference = df["low"] - stop_atr * atr

    day_labels = df.index.normalize()
    first_bar_of_day = pd.Series(day_labels, index=df.index).ne(
        pd.Series(day_labels, index=df.index).shift(1)
    )
    day_of_week = pd.Series(df.index.dayofweek, index=df.index)

    # hold_bars no genera un indicador continuo propio (solo rige la
    # temporizacion de salida), se deja declarado para cumplir el contrato.
    hold_bars_ref = pd.Series(float(hold_bars), index=df.index)

    return pd.DataFrame(
        {
            "prev_week_high": prev_high,
            "prev_week_low": prev_low,
            "prev_week_close": prev_close,
            "prev_week_range": prev_range,
            "prev_week_range_median26": prev_range_median26,
            "mid_range_threshold": mid_threshold,
            "vol_ratio": vol_ratio,
            "atr24": atr,
            "stop_reference": stop_reference,
            "first_bar_of_day": first_bar_of_day.astype(float),
            "day_of_week": day_of_week.astype(float),
            "hold_bars_ref": hold_bars_ref,
        },
        index=df.index,
    )


def generate_signals(df, frac_rango, vol_max, hold_bars, stop_atr):
    stats = _prev_week_stats(df)
    prev_high = stats["prev_high"]
    prev_low = stats["prev_low"]
    prev_close = stats["prev_close"]
    prev_range = stats["prev_range"]
    prev_range_median26 = stats["prev_range_median26"]

    mid_threshold = prev_low + frac_rango * (prev_high - prev_low)
    weak_close = prev_close < mid_threshold
    calm_vol = prev_range <= vol_max * prev_range_median26

    day_labels = df.index.normalize()
    first_bar_of_day = pd.Series(day_labels, index=df.index).ne(
        pd.Series(day_labels, index=df.index).shift(1)
    )
    is_week_start_day = pd.Series(df.index.dayofweek, index=df.index).isin([0, 1])

    entries = (first_bar_of_day & is_week_start_day & weak_close & calm_vol).fillna(
        False
    )
    entries = entries.astype(bool)

    atr = _compute_atr(df, _ATR_PERIOD)

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    atr_vals = atr.to_numpy()
    entries_arr = entries.to_numpy()

    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_stop_level = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if bars_held >= hold_bars or (
                not np.isnan(entry_stop_level) and close[i] < entry_stop_level
            ):
                exits_arr[i] = True
                in_position = False
                continue

        if (not in_position) and entries_arr[i]:
            entry_atr = atr_vals[i]
            if np.isnan(entry_atr):
                # sin ATR valido todavia no se puede fijar stop: no se abre
                continue
            in_position = True
            bars_held = 0
            entry_stop_level = low[i] - stop_atr * entry_atr

    exits = pd.Series(exits_arr, index=df.index)

    # No se abre posicion en las barras donde, por falta de ATR, no se
    # pudo fijar el stop (mismo criterio que en el bucle de salidas).
    valid_entry_mask = entries.copy()
    atr_missing = atr.isna()
    valid_entry_mask = valid_entry_mask & (~atr_missing)

    return valid_entry_mask.fillna(False), exits.fillna(False)