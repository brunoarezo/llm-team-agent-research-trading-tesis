import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_n": (20, 120, "int"),
    "pct_rango": (0.75, 0.97, "float"),
    "rec_min": (0.50, 0.90, "float"),
    "hold_max": (3, 30, "int"),
}


def _compute(df, rango_n, pct_rango, rec_min, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rango = high - low

    # Percentil del rango calculado SOLO con las rango_n barras previas a t
    # (shift(1) antes del rolling evita usar el propio rango[t]).
    rango_pctl_prev = (
        rango.shift(1).rolling(window=rango_n, min_periods=rango_n).quantile(pct_rango)
    )

    close_prev = close.shift(1)
    bajista = close < close_prev

    rango_excepcional = rango > rango_pctl_prev

    rango_safe = rango.replace(0.0, np.nan)
    recovery = (close - low) / rango_safe  # NaN si high==low -> no cumple recuperacion

    signal_bar = (rango_excepcional & bajista & (recovery > rec_min)).fillna(False)
    signal_bar = signal_bar.astype(bool)

    # Entrada en la apertura de t+1 -> la senal calculada en t se traslada una barra
    entries = signal_bar.shift(1).fillna(False).astype(bool)

    # High/low de la barra señal (t), disponibles en la barra de entrada (t+1)
    sig_high_at_entry = high.shift(1).where(entries)
    sig_low_at_entry = low.shift(1).where(entries)
    sig_high_active = sig_high_at_entry.ffill()
    sig_low_active = sig_low_at_entry.ffill()

    entry_id = entries.astype(int).cumsum()
    bars_since_entry = df.groupby(entry_id).cumcount()
    active = entry_id > 0

    exit_take = (close > sig_high_active).fillna(False)
    exit_stop = (close < sig_low_active).fillna(False)
    exit_time = active & (bars_since_entry >= hold_max)

    exits = ((exit_take | exit_stop | exit_time) & active).fillna(False).astype(bool)

    return {
        "rango": rango,
        "rango_pctl_prev": rango_pctl_prev,
        "recovery": recovery,
        "bajista": bajista.astype(bool),
        "rango_excepcional": rango_excepcional.astype(bool),
        "signal_bar": signal_bar,
        "sig_high_active": sig_high_active,
        "sig_low_active": sig_low_active,
        "bars_since_entry": bars_since_entry,
        "entries": entries,
        "exits": exits,
    }


def indicators(df, rango_n, pct_rango, rec_min, hold_max):
    c = _compute(df, rango_n, pct_rango, rec_min, hold_max)
    return pd.DataFrame(
        {
            "rango": c["rango"],
            "rango_pctl_prev": c["rango_pctl_prev"],
            "recovery": c["recovery"],
            "bajista": c["bajista"].astype(int),
            "rango_excepcional": c["rango_excepcional"].astype(int),
            "signal_bar": c["signal_bar"].astype(int),
            "sig_high_active": c["sig_high_active"],
            "sig_low_active": c["sig_low_active"],
            "bars_since_entry": c["bars_since_entry"],
        },
        index=df.index,
    )


def generate_signals(df, rango_n, pct_rango, rec_min, hold_max):
    c = _compute(df, rango_n, pct_rango, rec_min, hold_max)
    entries = c["entries"].reindex(df.index).fillna(False).astype(bool)
    exits = c["exits"].reindex(df.index).fillna(False).astype(bool)
    return entries, exits