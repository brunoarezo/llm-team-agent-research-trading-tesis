import pandas as pd
import numpy as np

PARAM_SPACE = {
    "eu_start_hour": (4, 10, "int"),
    "us_open_hour": (11, 17, "int"),
    "k_atr": (0.1, 2.0, "float"),
    "hold_max": (2, 20, "int"),
    "atr_period": (5, 30, "int"),
}

_US_SESSION_LEN_H = 7  # duración fija de la sesión americana usada como backstop de cierre


def indicators(df, eu_start_hour, us_open_hour, k_atr, hold_max, atr_period):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    us_close_hour = us_open_hour + _US_SESSION_LEN_H

    hour = df.index.hour
    is_eu = (hour >= eu_start_hour) & (hour < us_open_hour)
    is_us_session = (hour >= us_open_hour) & (hour < us_close_hour)

    day_key = df.index.normalize()

    # ATR(atr_period) causal (Wilder simple): usa close de la barra anterior, nunca futura.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()
    atr_safe = atr.replace(0.0, np.nan)

    # Mínimo europeo: mínimo ACUMULADO (no del rango completo) dentro de la sesión europea,
    # calculado con cummin (solo pasado+presente) y luego propagado hacia adelante (ffill,
    # que también solo usa información pasada) dentro del mismo día. Nunca usa barras futuras.
    low_in_eu = low.where(is_eu, np.nan)
    eu_low_running = low_in_eu.groupby(day_key).cummin()
    european_low = eu_low_running.groupby(day_key).ffill()

    displacement = european_low - close
    displacement_atr = displacement / atr_safe

    out = pd.DataFrame(
        {
            "atr": atr,
            "european_low": european_low,
            "displacement": displacement,
            "displacement_atr": displacement_atr,
            "is_eu_session": is_eu.astype(int),
            "is_us_session": is_us_session.astype(int),
        },
        index=df.index,
    )
    return out


def generate_signals(df, eu_start_hour, us_open_hour, k_atr, hold_max, atr_period):
    ind = indicators(df, eu_start_hour, us_open_hour, k_atr, hold_max, atr_period)

    close = df["close"]
    european_low = ind["european_low"]
    displacement_atr = ind["displacement_atr"]
    is_us_session = ind["is_us_session"].astype(bool)

    hour = df.index.hour
    us_close_hour = us_open_hour + _US_SESSION_LEN_H
    day_key = df.index.normalize()

    displaced = is_us_session & displacement_atr.notna() & (displacement_atr > k_atr)

    # Solo la primera barra del día que cumple la condición dispara señal (desplazamiento
    # ya materializado y cerrado); esto usa cumsum sobre pasado+presente, nada futuro.
    signal_count = displaced.groupby(day_key).cumsum()
    first_signal = displaced & (signal_count == 1)

    # Entrada en la apertura de la barra siguiente al cierre que confirmó el desplazamiento.
    entries = first_signal.shift(1, fill_value=False).astype(bool)

    n = len(df)
    idx_pos = np.arange(n)
    entry_pos = pd.Series(np.where(entries.to_numpy(), idx_pos, np.nan), index=df.index)
    last_entry_pos = entry_pos.ffill()
    bars_since_entry = idx_pos - last_entry_pos.to_numpy()
    has_open_ref = ~np.isnan(last_entry_pos.to_numpy())

    hold_exit = has_open_ref & (bars_since_entry >= hold_max)
    recover_exit = (close >= european_low).to_numpy() & has_open_ref
    session_close_exit = (hour >= us_close_hour)

    exits = pd.Series(hold_exit | recover_exit | session_close_exit, index=df.index)
    exits = exits.fillna(False).astype(bool)
    entries = entries.fillna(False).astype(bool)

    return entries, exits