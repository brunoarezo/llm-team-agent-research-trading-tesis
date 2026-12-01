import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio_eu": (4, 10, "int"),   # hora (UTC) de inicio del tramo europeo (contado físico)
    "hora_ancla": (10, 16, "int"),      # hora (UTC) de cierre del tramo europeo / ancla de medición
    "hora_salida": (17, 23, "int"),     # hora (UTC) de cierre del pit americano / salida
    "k_atr": (0.1, 2.0, "float"),       # múltiplo de ATR exigido al retorno acumulado europeo
    "n_atr": (5, 30, "int"),            # periodo del ATR
}


def _base_series(df, hora_inicio_eu, hora_ancla, n_atr):
    """Calcula las series continuas causales compartidas por indicators() y generate_signals()."""
    idx = df.index
    day_key = idx.date  # clave de agrupación por día de calendario, no usa info futura

    # --- ATR causal (rolling hacia atrás, sin center) ---
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=int(n_atr), min_periods=int(n_atr)).mean()

    # --- apertura del tramo europeo, propagada solo hacia adelante (ffill) dentro del mismo día ---
    is_session_start = (idx.hour == hora_inicio_eu)
    open_at_start = df["open"].where(is_session_start)
    # ffill dentro de cada día: usa únicamente barras ya cerradas anteriores del mismo día,
    # nunca barras futuras. Se resetea cada día porque se agrupa por day_key.
    eu_open = open_at_start.groupby(day_key).ffill()

    # --- retorno acumulado (en unidades de precio) desde la apertura europea hasta el cierre actual ---
    ret_acum = df["close"] - eu_open

    return day_key, atr, eu_open, ret_acum


def indicators(df, hora_inicio_eu, hora_ancla, hora_salida, k_atr, n_atr):
    day_key, atr, eu_open, ret_acum = _base_series(df, hora_inicio_eu, hora_ancla, n_atr)

    idx = df.index
    is_entry_bar = (idx.hour == hora_ancla) & eu_open.notna() & ret_acum.notna()

    long_condition = (
        is_entry_bar
        & atr.notna()
        & (ret_acum > 0)
        & (ret_acum > (k_atr * atr))
    )

    # low de la barra de entrada, propagado hacia adelante SOLO dentro del mismo día
    # (barra de entrada incluida en sí misma, nunca hacia atrás)
    entry_low_bar = df["low"].where(long_condition)
    entry_low = entry_low_bar.groupby(day_key).ffill()

    out = pd.DataFrame(index=df.index)
    out["eu_open"] = eu_open
    out["ret_acum"] = ret_acum
    out["atr"] = atr
    out["entry_low"] = entry_low
    return out


def generate_signals(df, hora_inicio_eu, hora_ancla, hora_salida, k_atr, n_atr):
    day_key, atr, eu_open, ret_acum = _base_series(df, hora_inicio_eu, hora_ancla, n_atr)

    idx = df.index
    is_entry_bar = (idx.hour == hora_ancla) & eu_open.notna() & ret_acum.notna()

    entries = (
        is_entry_bar
        & atr.notna()
        & (ret_acum > 0)
        & (ret_acum > (k_atr * atr))
    ).fillna(False)

    # low de la barra de entrada, propagado causalmente (ffill) solo dentro del mismo día
    entry_low_bar = df["low"].where(entries)
    entry_low = entry_low_bar.groupby(day_key).ffill()

    is_exit_time = (idx.hour == hora_salida)
    stop_hit = (df["low"] < entry_low) & entry_low.notna()

    exits = ((is_exit_time | stop_hit) & entry_low.notna()).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits