import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_threshold": (0.003, 0.02, "float"),
    "stop_pct": (0.005, 0.03, "float"),
    "atr_mult": (0.8, 2.5, "float"),
    "n_atr": (5, 30, "int"),
}


def _daily_context(df, n_atr):
    """Construye, para cada barra intradía, el retorno y el rango de la
    sesión de trading anterior ya cerrada, y el rango medio de referencia
    calculado únicamente con sesiones previas a esa. No se usa ningún
    shift() sobre un DatetimeIndex (eso es lo que provocaba el
    NullFrequencyError): todos los shift() se aplican sobre Series de
    valores con desplazamiento posicional, lo cual no requiere freq."""
    idx = df.index
    date = idx.normalize()
    dow = idx.dayofweek  # lunes=0, martes=1, ...

    g = df.groupby(date)
    day_open = g["open"].transform("first")
    day_high = g["high"].transform("max")
    day_low = g["low"].transform("min")
    day_close = g["close"].transform("last")
    bar_pos = g.cumcount()
    bar_pos_from_end = g.cumcount(ascending=False)

    first_bar_of_day = (bar_pos == 0).to_numpy()
    last_bar_of_day = (bar_pos_from_end == 0).to_numpy()

    # tabla compacta con un registro por día de trading, ordenada
    # cronológicamente, sin tocar el índice de fechas con shift()
    daily = pd.DataFrame(
        {
            "open": day_open.to_numpy(),
            "high": day_high.to_numpy(),
            "low": day_low.to_numpy(),
            "close": day_close.to_numpy(),
        },
        index=date,
    )
    daily = daily[~daily.index.duplicated(keep="first")].sort_index()

    daily_ret = daily["close"] / daily["open"] - 1.0
    daily_range = daily["high"] - daily["low"]

    # media de rangos diarios de los n_atr días anteriores a cada día,
    # sin incluir el propio día (shift posicional, no requiere freq)
    ref_avg_range = daily_range.rolling(n_atr, min_periods=n_atr).mean().shift(1)
    ref_avg_range = ref_avg_range.replace(0.0, np.nan)

    # se desplazan los valores del día D hacia el día siguiente (D+1) para
    # poder consultarlos, ya cerrados, desde la sesión posterior
    prev_ret = daily_ret.shift(1)
    prev_range = daily_range.shift(1)
    prev_ref_avg_range = ref_avg_range.shift(1)

    prev_ret_bar = prev_ret.reindex(date).to_numpy()
    prev_range_bar = prev_range.reindex(date).to_numpy()
    prev_ref_avg_range_bar = prev_ref_avg_range.reindex(date).to_numpy()

    out = pd.DataFrame(index=idx)
    out["dow"] = dow
    out["first_bar_of_day"] = first_bar_of_day
    out["last_bar_of_day"] = last_bar_of_day
    out["day_open"] = day_open.to_numpy()
    out["prev_day_return"] = prev_ret_bar
    out["prev_day_range"] = prev_range_bar
    out["prev_day_ref_avg_range"] = prev_ref_avg_range_bar
    out["range_ratio"] = out["prev_day_range"] / out["prev_day_ref_avg_range"]
    return out


def indicators(df, ret_threshold, stop_pct, atr_mult, n_atr):
    ctx = _daily_context(df, n_atr)

    out = pd.DataFrame(index=df.index)
    out["prev_day_return"] = ctx["prev_day_return"]
    out["prev_day_range"] = ctx["prev_day_range"]
    out["prev_day_ref_avg_range"] = ctx["prev_day_ref_avg_range"]
    out["range_ratio"] = ctx["range_ratio"]
    out["ret_threshold_line"] = -ret_threshold
    out["atr_mult_line"] = atr_mult
    out["stop_price"] = ctx["day_open"] * (1.0 - stop_pct)
    return out


def generate_signals(df, ret_threshold, stop_pct, atr_mult, n_atr):
    ctx = _daily_context(df, n_atr)

    is_tuesday = ctx["dow"] == 1
    is_first_bar = ctx["first_bar_of_day"]
    is_last_bar = ctx["last_bar_of_day"]

    weak_monday = ctx["prev_day_return"] < -ret_threshold
    real_discharge = ctx["range_ratio"] > atr_mult

    entries = is_tuesday & is_first_bar & weak_monday & real_discharge
    entries = entries.fillna(False).astype(bool)

    stop_price = ctx["day_open"] * (1.0 - stop_pct)
    stop_hit = is_tuesday & (df["low"] <= stop_price)

    exits = is_tuesday & (is_last_bar | stop_hit)
    exits = exits.fillna(False).astype(bool)

    return entries, exits