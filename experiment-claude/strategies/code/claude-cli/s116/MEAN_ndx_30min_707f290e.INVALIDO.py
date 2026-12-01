import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_gap": (0.1, 1.0, "float"),
    "frac_recuperacion": (0.3, 0.9, "float"),
    "n_atr": (5, 40, "int"),
    "hold_max": (2, 20, "int"),
}


def _session_day_labels(df):
    # Etiqueta de día de sesión a partir del índice (solo usa la marca de
    # tiempo de la propia barra, disponible en tiempo real).
    return pd.Series(df.index.date, index=df.index)


def indicators(df, umbral_gap, frac_recuperacion, n_atr, hold_max):
    day = _session_day_labels(df)

    # Primera y última barra de cada sesión (americana), determinadas solo
    # por la fecha de calendario de cada barra.
    is_first_bar = ~day.duplicated(keep="first")
    is_last_bar = ~day.duplicated(keep="last")

    # Agregados por sesión (día) usando únicamente barras de ese mismo día.
    daily_high = df["high"].groupby(day).max()
    daily_low = df["low"].groupby(day).min()
    daily_range = daily_high - daily_low
    daily_last_close = df["close"].groupby(day).last()

    # ATR diario y cierre de la sesión previa: se calculan por día y se
    # desplazan UN día completo hacia adelante en el índice diario, de modo
    # que el valor asignado al día D solo usa información de los días
    # D-n_atr .. D-1 (sesiones ya cerradas), nunca del propio día D.
    atr_d_daily = daily_range.rolling(n_atr, min_periods=n_atr).mean().shift(1)
    prev_close_daily = daily_last_close.shift(1)

    atr_d = day.map(atr_d_daily)
    prev_close = day.map(prev_close_daily)

    # Hueco de apertura en unidades ABSOLUTAS de precio (mismas unidades que
    # atr_d, que también es un rango absoluto de precio) para que el
    # umbral umbral_gap sea comparable y realmente condicione la entrada.
    gap = df["open"] - prev_close
    gap_threshold = -umbral_gap * atr_d

    # Recuperación intrabarra de la propia barra (usa solo su OHLC, ya
    # cerrada). Si la barra tiene rango nulo, se considera recuperación
    # completa (close = high = low).
    bar_range = df["high"] - df["low"]
    recup_frac = pd.Series(
        np.where(bar_range > 0, (df["close"] - df["low"]) / bar_range.replace(0, np.nan), 1.0),
        index=df.index,
    )
    recup_level = df["low"] + frac_recuperacion * bar_range

    out = pd.DataFrame(
        {
            "gap": gap,
            "atr_d": atr_d,
            "gap_threshold": gap_threshold,
            "recup_frac": recup_frac,
            "recup_level": recup_level,
            "prev_close": prev_close,
            "is_first_bar": is_first_bar,
            "is_last_bar": is_last_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_gap, frac_recuperacion, n_atr, hold_max):
    ind = indicators(df, umbral_gap, frac_recuperacion, n_atr, hold_max)

    valid = ind["atr_d"].notna() & ind["prev_close"].notna()
    gap_condition = ind["gap"] < ind["gap_threshold"]
    recovery_condition = ind["recup_frac"] >= frac_recuperacion

    raw_entry = ind["is_first_bar"] & valid & gap_condition & recovery_condition
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    prev_close = ind["prev_close"].to_numpy()
    last_bar = ind["is_last_bar"].to_numpy()
    entry_flags = raw_entry.to_numpy()

    position_open = False
    bars_since_entry = 0

    for i in range(n):
        if position_open:
            bars_since_entry += 1
            gap_closed = close[i] >= prev_close[i]
            hold_exceeded = bars_since_entry >= hold_max
            forced_close = bool(last_bar[i])
            if gap_closed or hold_exceeded or forced_close:
                exits.iloc[i] = True
                position_open = False
        elif entry_flags[i]:
            entries.iloc[i] = True
            position_open = True
            bars_since_entry = 0

    return entries, exits