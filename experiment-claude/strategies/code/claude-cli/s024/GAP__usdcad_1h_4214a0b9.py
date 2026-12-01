import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),        # ventana de ATR, en dias equivalentes (se traduce a horas x24)
    "gap_entry_atr": (0.15, 0.6, "float"),  # umbral minimo del hueco bajista, en unidades de ATR
    "gap_max_atr": (1.0, 3.0, "float"),     # tope maximo del hueco (por encima, se descarta: hay noticia real)
    "fill_pct": (0.5, 0.95, "float"),       # fraccion del hueco que debe rellenarse para salir en objetivo
    "stop_ext_atr": (0.5, 2.0, "float"),    # extension adicional (en ATR) bajo la apertura del lunes para el stop
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def _core(df, atr_period, gap_entry_atr, gap_max_atr, fill_pct, stop_ext_atr):
    idx = df.index
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # ATR causal: solo usa barras pasadas y la propia barra ya cerrada.
    tr = _true_range(df)
    window = max(int(atr_period) * 24, 2)
    atr = tr.rolling(window=window, min_periods=window).mean()
    atr_prev = atr.shift(1)  # ATR conocido ANTES de la barra actual

    dow = pd.Series(idx.dayofweek, index=idx)
    prev_dow = dow.shift(1)
    first_bar_of_week = (dow == 0) & (prev_dow != 0)

    prev_close = close.shift(1)
    gap_raw = (open_ - prev_close) / atr_prev
    gap = gap_raw.where(first_bar_of_week)

    # Referencias del hueco, fijadas en la primera barra de la semana y
    # propagadas hacia adelante solo con datos ya conocidos (ffill).
    friday_close_ref = prev_close.where(first_bar_of_week).ffill()
    monday_open_ref = open_.where(first_bar_of_week).ffill()
    entry_atr_ref = atr_prev.where(first_bar_of_week).ffill()

    iso = idx.isocalendar()
    week_id = pd.Series(
        iso["year"].astype(int).values * 100 + iso["week"].astype(int).values,
        index=idx,
    )

    gap_condition = (gap < -gap_entry_atr) & (gap.abs() < gap_max_atr)
    gap_condition = gap_condition.fillna(False)
    confirm = close > low  # el cierre absorbe el minimo inicial de la barra

    entries = (first_bar_of_week & gap_condition & confirm).fillna(False)

    entry_marker = entries.astype(float)
    has_entry = entry_marker.groupby(week_id).cummax().astype(bool)
    bars_since_entry = week_id.groupby(week_id).cumcount()
    bars_since_entry = pd.Series(bars_since_entry.values, index=idx)

    target_price = monday_open_ref + fill_pct * (friday_close_ref - monday_open_ref)
    stop_price = monday_open_ref - stop_ext_atr * entry_atr_ref

    price_filled = high >= target_price
    time_exit = bars_since_entry >= 5
    stop_hit = low <= stop_price

    exits = (has_entry & (price_filled | time_exit | stop_hit)).fillna(False)

    return {
        "gap_atr": gap,
        "atr": atr,
        "friday_close_ref": friday_close_ref,
        "monday_open_ref": monday_open_ref,
        "target_price": target_price,
        "stop_price": stop_price,
        "bars_since_entry": bars_since_entry.astype(float),
        "has_entry": has_entry,
        "entries": entries,
        "exits": exits,
    }


def indicators(df, atr_period, gap_entry_atr, gap_max_atr, fill_pct, stop_ext_atr):
    core = _core(df, atr_period, gap_entry_atr, gap_max_atr, fill_pct, stop_ext_atr)
    out = pd.DataFrame(
        {
            "gap_atr": core["gap_atr"],
            "atr": core["atr"],
            "friday_close_ref": core["friday_close_ref"],
            "monday_open_ref": core["monday_open_ref"],
            "target_price": core["target_price"],
            "stop_price": core["stop_price"],
            "bars_since_entry": core["bars_since_entry"],
            "has_entry": core["has_entry"].astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, gap_entry_atr, gap_max_atr, fill_pct, stop_ext_atr):
    core = _core(df, atr_period, gap_entry_atr, gap_max_atr, fill_pct, stop_ext_atr)
    entries = core["entries"].reindex(df.index).fillna(False).astype(bool)
    exits = core["exits"].reindex(df.index).fillna(False).astype(bool)
    return entries, exits