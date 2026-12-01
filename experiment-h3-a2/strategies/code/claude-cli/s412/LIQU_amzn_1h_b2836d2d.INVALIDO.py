import pandas as pd
import numpy as np

PARAM_SPACE = {
    "imb_thresh": (0.003, 0.02, "float"),
    "act_mult": (0.8, 2.0, "float"),
    "hold_bars": (1, 3, "int"),
    "take_pct": (0.002, 0.02, "float"),
}


def _day_key(df):
    idx = pd.to_datetime(df.index)
    return idx.normalize()


def _compute_fields(df, hold_bars):
    day_key = _day_key(df)
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    grp = pd.Series(day_key, index=df.index)

    day_open = close.groupby(grp).transform("first")
    # usar open real del dia, no close: primer open del dia
    day_open = df["open"].groupby(grp).transform("first")

    bar_pos = grp.groupby(grp).cumcount()
    day_len = close.groupby(grp).transform("size")
    bars_from_end = (day_len - 1 - bar_pos).astype(int)

    day_ret = close / day_open - 1.0

    day_cum_vol = volume.groupby(grp).cumsum()

    # minimo de las barras previas del dia (sin incluir la actual)
    prev_min_low = low.groupby(grp, group_keys=False).apply(
        lambda s: s.shift(1).cummin()
    )

    is_entry_bar = bars_from_end == hold_bars

    # volumen acumulado del dia en la barra de entrada, difundido a todo el dia
    vol_at_entry_bar = day_cum_vol.where(is_entry_bar)
    vol_at_entry_bar_bc = vol_at_entry_bar.groupby(grp).transform("max")

    # serie diaria (un valor por dia) para promediar los ultimos 20 dias previos
    day_level_vol = vol_at_entry_bar_bc.groupby(grp).first()
    rolling_avg_day = day_level_vol.rolling(20, min_periods=5).mean().shift(1)
    rolling_avg_bc = pd.Series(grp).map(rolling_avg_day)
    rolling_avg_bc.index = df.index

    vol_ratio = vol_at_entry_bar_bc / rolling_avg_bc

    # precio de entrada del dia (si lo hubo), propagado hacia adelante dentro del dia
    entry_price = close.where(is_entry_bar)
    entry_price_ffill = entry_price.groupby(grp, group_keys=False).apply(
        lambda s: s.ffill()
    )
    # solo valido para barras posteriores a la entrada (no antes)
    entry_price_ffill = entry_price_ffill.where(bars_from_end <= hold_bars)

    ret_since_entry = close / entry_price_ffill - 1.0

    return {
        "grp": grp,
        "day_ret": day_ret,
        "bars_from_end": bars_from_end,
        "vol_ratio": vol_ratio,
        "prev_min_low": prev_min_low,
        "close_minus_min_low": close - prev_min_low,
        "ret_since_entry": ret_since_entry,
        "is_entry_bar": is_entry_bar,
    }


def indicators(df, imb_thresh, act_mult, hold_bars, take_pct):
    f = _compute_fields(df, hold_bars)
    out = pd.DataFrame(index=df.index)
    out["day_ret"] = f["day_ret"]
    out["vol_ratio"] = f["vol_ratio"]
    out["close_minus_min_low"] = f["close_minus_min_low"]
    out["ret_since_entry"] = f["ret_since_entry"]
    out["bars_from_end"] = f["bars_from_end"]
    return out


def generate_signals(df, imb_thresh, act_mult, hold_bars, take_pct):
    f = _compute_fields(df, hold_bars)
    close = df["close"]

    entries = (
        f["is_entry_bar"]
        & (f["day_ret"] <= -imb_thresh)
        & (f["vol_ratio"] > act_mult)
        & (close > f["prev_min_low"])
    )
    entries = entries.fillna(False)

    # dia en el que efectivamente se disparo una entrada, difundido a todas sus barras
    entered_day = entries.groupby(f["grp"]).transform("max")

    in_hold_window = f["bars_from_end"] < hold_bars
    at_session_close = f["bars_from_end"] == 0
    take_profit_hit = f["ret_since_entry"] >= take_pct
    take_profit_hit = take_profit_hit.fillna(False)

    exits = entered_day & in_hold_window & (at_session_close | take_profit_hit)
    exits = exits.fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits