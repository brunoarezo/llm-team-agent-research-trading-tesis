import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_std": (15, 60, "int"),
    "umbral_std": (0.5, 2.5, "float"),
    "recovery_frac": (0.3, 0.9, "float"),
    "atr_period": (5, 30, "int"),
    "atr_mult": (0.5, 3.0, "float"),
}


def _core(df, ventana_std, umbral_std, recovery_frac, atr_period, atr_mult):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)

    # --- Estructura de sesiones (solo usa timestamps, no precios futuros) ---
    date = pd.Series(df.index.date, index=df.index)
    is_first_bar = date.ne(date.shift(1))
    is_first_bar.iloc[0] = True
    day_id = is_first_bar.cumsum()

    # --- Hueco de apertura ---
    gap = open_ / prev_close - 1.0
    gap_points = open_ - prev_close

    gap_first = gap.where(is_first_bar)
    gap_first_valid = gap_first.dropna()
    min_per = max(10, ventana_std // 2)
    # shift(1) para excluir el hueco del propio día del cálculo de su desviación típica
    gap_std_valid = gap_first_valid.shift(1).rolling(
        window=ventana_std, min_periods=min_per
    ).std()
    gap_std = gap_std_valid.reindex(df.index).ffill()

    entry_threshold = -umbral_std * gap_std  # línea continua de referencia

    # --- ATR causal ---
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    # --- Condición de entrada (solo evaluable en la primera barra del día) ---
    gap_no_ampliando = close > low  # el cierre de la barra quedó por encima de su mínimo
    raw_entry = (
        is_first_bar
        & gap.notna()
        & gap_std.notna()
        & (gap < entry_threshold)
        & gap_no_ampliando
    )
    entries = raw_entry.fillna(False)

    # --- Precio objetivo y stop, fijados en la barra de entrada ---
    target_price_at_entry = (prev_close + (1.0 - recovery_frac) * gap_points).where(entries)
    entry_price_at_entry = close.where(entries)
    stop_price_at_entry = (close - atr_mult * atr).where(entries)
    entry_day_at_entry = day_id.where(entries)

    target_ff = target_price_at_entry.ffill()
    entry_price_ff = entry_price_at_entry.ffill()
    stop_ff = stop_price_at_entry.ffill()
    entry_day_ff = entry_day_at_entry.ffill()

    same_day_after_entry = (day_id == entry_day_ff) & (~entries)
    next_day_first_bar = is_first_bar & (day_id == (entry_day_ff + 1))

    target_hit = same_day_after_entry & (close >= target_ff)
    stop_hit = same_day_after_entry & (low <= stop_ff)
    forced_close = next_day_first_bar & entry_day_ff.notna()

    exits = (target_hit | stop_hit | forced_close).fillna(False)

    return {
        "gap": gap,
        "gap_points": gap_points,
        "gap_std": gap_std,
        "entry_threshold": entry_threshold,
        "atr": atr,
        "entry_price": entry_price_ff,
        "target_price": target_ff,
        "stop_price": stop_ff,
        "entries": entries,
        "exits": exits,
    }


def indicators(df, ventana_std, umbral_std, recovery_frac, atr_period, atr_mult):
    c = _core(df, ventana_std, umbral_std, recovery_frac, atr_period, atr_mult)
    return pd.DataFrame(
        {
            "gap": c["gap"],
            "gap_points": c["gap_points"],
            "gap_std": c["gap_std"],
            "entry_threshold": c["entry_threshold"],
            "atr": c["atr"],
            "entry_price": c["entry_price"],
            "target_price": c["target_price"],
            "stop_price": c["stop_price"],
        },
        index=df.index,
    )


def generate_signals(df, ventana_std, umbral_std, recovery_frac, atr_period, atr_mult):
    c = _core(df, ventana_std, umbral_std, recovery_frac, atr_period, atr_mult)
    entries = c["entries"].astype(bool)
    exits = c["exits"].astype(bool)
    return entries, exits