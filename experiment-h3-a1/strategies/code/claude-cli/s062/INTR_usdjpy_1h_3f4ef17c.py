import pandas as pd

PARAM_SPACE = {
    "comp_k": (0.3, 3.0, "float"),
    "n_ref": (5, 30, "int"),
    "tp_k": (0.3, 3.0, "float"),
    "exit_hour": (12, 20, "int"),
}

ASIAN_HOURS = list(range(0, 6))        # barras cuyo inicio cae en 00:00-06:00 UTC
EURO_ENTRY_HOURS = list(range(7, 12))  # barras cuyo inicio cae en 07:00-11:00 UTC


def _session_data(df):
    """Devuelve (asian_high, asian_low, date) alineados con df.index, sin usar
    información futura: el rango asiático solo está disponible desde la barra
    en la que cierra la ventana 00:00-06:00 UTC en adelante, dentro del mismo día."""
    idx = df.index
    hour = pd.Series(idx.hour, index=idx)
    date = pd.Series(idx.normalize(), index=idx)

    asian_mask = hour.isin(ASIAN_HOURS)
    high_asia_only = df["high"].where(asian_mask)
    low_asia_only = df["low"].where(asian_mask)

    day_high = high_asia_only.groupby(date).transform("max")
    day_low = low_asia_only.groupby(date).transform("min")

    known_mask = hour >= (ASIAN_HOURS[-1] + 1)  # hora >= 6
    asian_high = day_high.where(known_mask)
    asian_low = day_low.where(known_mask)
    return asian_high, asian_low, date


def _reference_amplitude(asian_high, asian_low, date, n_ref):
    """Media histórica (excluyendo el día actual) de la amplitud del rango
    asiático, usada como referencia de compresión."""
    asian_amp = asian_high - asian_low
    daily_amp = asian_amp.groupby(date).max()  # un valor real (no NaN) por día
    ref_avg_daily = daily_amp.rolling(window=n_ref, min_periods=1).mean().shift(1)
    ref_avg = date.map(ref_avg_daily)
    return asian_amp, ref_avg


def indicators(df, comp_k, n_ref, tp_k, exit_hour):
    asian_high, asian_low, date = _session_data(df)
    asian_amp, ref_avg = _reference_amplitude(asian_high, asian_low, date, n_ref)
    compression_ok = asian_amp < (comp_k * ref_avg)

    out = pd.DataFrame(index=df.index)
    out["asian_high"] = asian_high
    out["asian_low"] = asian_low
    out["asian_amp"] = asian_amp
    out["ref_avg_amp"] = ref_avg
    out["compression_ok"] = compression_ok.astype(float)
    return out


def generate_signals(df, comp_k, n_ref, tp_k, exit_hour):
    asian_high, asian_low, date = _session_data(df)
    asian_amp, ref_avg = _reference_amplitude(asian_high, asian_low, date, n_ref)
    compression_ok = (asian_amp < (comp_k * ref_avg)).fillna(False)

    hour = pd.Series(df.index.hour, index=df.index)
    euro_window = hour.isin(EURO_ENTRY_HOURS)

    breakout_raw = (
        (df["close"] > asian_high)
        & euro_window
        & compression_ok
        & asian_high.notna()
    )

    # Una sola entrada por día: solo la primera barra que rompe dentro de la ventana europea.
    day_count = breakout_raw.groupby(date).cumsum()
    entries = breakout_raw & (day_count == 1)

    # Precio de entrada conocido desde la barra de entrada en adelante (mismo día, causal).
    entry_price = df["close"].where(entries)
    entry_price_ffill = entry_price.groupby(date).ffill()
    has_position_today = entry_price_ffill.notna()

    time_exit = hour == exit_hour
    failed_breakout_exit = df["close"] < asian_high
    tp_level = entry_price_ffill + tp_k * asian_amp
    tp_exit = df["close"] >= tp_level

    exits = has_position_today & (time_exit | failed_breakout_exit | tp_exit) & (~entries)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)
    return entries, exits