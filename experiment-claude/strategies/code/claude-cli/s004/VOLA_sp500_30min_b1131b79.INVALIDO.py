import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_bars": (2, 8, "int"),
    "comp_pct": (0.3, 0.9, "float"),
    "vol_mult": (0.8, 3.0, "float"),
    "target_mult": (1.0, 5.0, "float"),
    "range_lookback_days": (10, 40, "int"),
}


def _daily_keys(df):
    return pd.Series(df.index.date, index=df.index)


def indicators(df, k_bars, comp_pct, vol_mult, target_mult, range_lookback_days):
    dates = _daily_keys(df)
    grp = df.groupby(dates)

    # posición (0-indexada) de la barra dentro de su día: usa solo el orden
    # ya visto hasta la barra actual, nunca barras futuras.
    bar_num_in_day = grp.cumcount()

    # rango de apertura: solo se calculan con las primeras k_bars barras de
    # cada día (iloc[:k_bars]), nunca con barras posteriores del mismo día.
    or_high = grp["high"].transform(lambda s: s.iloc[:k_bars].max())
    or_low = grp["low"].transform(lambda s: s.iloc[:k_bars].min())
    or_amp = or_high - or_low

    # amplitud diaria del rango de apertura, una sola vez por día
    daily_amp = df.groupby(dates).apply(
        lambda g: g["high"].iloc[:k_bars].max() - g["low"].iloc[:k_bars].min()
    )
    # mediana de los N días PREVIOS: shift(1) excluye el día actual, así el
    # valor de cada día solo usa información de días ya cerrados.
    median_amp_daily = daily_amp.shift(1).rolling(
        range_lookback_days, min_periods=5
    ).median()
    median_amp = dates.map(median_amp_daily)

    # volumen medio de las últimas 20 barras (ventana pasada+actual, sin
    # información futura)
    avg_vol_20 = df["volume"].rolling(20, min_periods=20).mean()

    # nivel de objetivo medido desde el máximo del rango de apertura
    target_level = or_high + target_mult * or_amp
    stop_level = or_low

    # la barra en la que ya se completó el rango de apertura
    eligible = bar_num_in_day >= k_bars

    # primera barra de cada día (usa la fecha de la barra ANTERIOR, shift(1)
    # es información pasada, nunca futura) -> se usa para forzar el cierre
    # de la posición al empezar la sesión siguiente, sin mirar hacia adelante
    new_day = dates.ne(dates.shift(1))

    out = pd.DataFrame(
        {
            "bar_num_in_day": bar_num_in_day.astype(float),
            "or_high": or_high,
            "or_low": or_low,
            "or_amp": or_amp,
            "median_amp": median_amp,
            "avg_vol_20": avg_vol_20,
            "target_level": target_level,
            "stop_level": stop_level,
            "eligible": eligible.astype(float),
            "new_day": new_day.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_bars, comp_pct, vol_mult, target_mult, range_lookback_days):
    ind = indicators(df, k_bars, comp_pct, vol_mult, target_mult, range_lookback_days)
    dates = _daily_keys(df)

    eligible = ind["eligible"] > 0.5

    compression_ok = ind["or_amp"] < (comp_pct * ind["median_amp"])
    volume_ok = df["volume"] > (vol_mult * ind["avg_vol_20"])
    breakout_ok = df["close"] > ind["or_high"]

    raw_entry = (
        eligible
        & breakout_ok
        & volume_ok
        & compression_ok
        & ind["median_amp"].notna()
        & ind["or_amp"].notna()
    )

    # como máximo una entrada por día: solo la primera barra que cumple la
    # condición dentro del día dispara (cumsum es causal, solo mira hacia
    # atrás dentro del propio día)
    entry_rank = raw_entry.groupby(dates).cumsum()
    entries = raw_entry & (entry_rank == 1)

    stop_hit = df["low"] <= ind["stop_level"]
    target_hit = df["high"] >= ind["target_level"]
    # aproximación causal del cierre de sesión: se fuerza la salida en la
    # primera barra del día siguiente (dato ya conocido en ese instante, no
    # se usa ninguna barra futura respecto de esa barra)
    session_close = ind["new_day"] > 0.5

    exits = stop_hit | target_hit | session_close

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits