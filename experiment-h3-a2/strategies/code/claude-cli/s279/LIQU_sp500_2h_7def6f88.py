import pandas as pd
import numpy as np

PARAM_SPACE = {
    "p_umbral": (0.05, 0.50, "float"),
    "sma_n": (10, 60, "int"),
    "hold_bars": (1, 12, "int"),
}


def _prev_day_stats(df, sma_n):
    """Calcula, para cada barra, los estadísticos del día de negociación
    ANTERIOR (rango y cierre) desplazados de forma puramente posicional
    (Series.shift, sin freq), evitando cualquier shift sobre el índice."""
    day = pd.Series(df.index.normalize(), index=df.index)

    # Primera barra de cada día: aquella cuyo día difiere del día de la
    # barra inmediatamente anterior (comparación hacia atrás, causal).
    first_bar_of_day = day.ne(day.shift(1)) & day.shift(1).notna()
    first_bar_of_day.iloc[0] = False  # sin día previo completo aún

    # Rango y cierre acumulados DENTRO del día en curso (expanding, causal).
    day_cummax_high = df["high"].groupby(day).cummax()
    day_cummin_low = df["low"].groupby(day).cummin()

    # SMA sobre el cierre intradía, solo con barras ya cerradas.
    sma = df["close"].rolling(window=sma_n, min_periods=sma_n).mean()

    # En la ULTIMA barra de un día, los acumulados de arriba YA contienen
    # el máximo/mínimo/cierre/SMA finales de ese día. Trasladamos esos
    # valores a la barra siguiente (shift posicional, sin freq) para que
    # estén disponibles, sin adelanto de información, en la primera barra
    # del día siguiente.
    prev_day_max = day_cummax_high.shift(1)
    prev_day_min = day_cummin_low.shift(1)
    prev_day_close = df["close"].shift(1)
    prev_day_sma = sma.shift(1)

    rango = prev_day_max - prev_day_min
    rango_valido = rango > 0
    p = pd.Series(np.nan, index=df.index)
    p[rango_valido] = (prev_day_close[rango_valido] - prev_day_min[rango_valido]) / rango[rango_valido]

    return {
        "first_bar_of_day": first_bar_of_day,
        "prev_day_max": prev_day_max,
        "prev_day_min": prev_day_min,
        "prev_day_close": prev_day_close,
        "prev_day_sma": prev_day_sma,
        "p": p,
    }


def indicators(df, p_umbral, sma_n, hold_bars):
    stats = _prev_day_stats(df, sma_n)

    out = pd.DataFrame(index=df.index)
    out["p"] = stats["p"]
    out["prev_day_close"] = stats["prev_day_close"]
    out["prev_day_max"] = stats["prev_day_max"]
    out["prev_day_min"] = stats["prev_day_min"]
    out["prev_day_sma"] = stats["prev_day_sma"]
    out["first_bar_of_day"] = stats["first_bar_of_day"].astype(float)
    out["entry_condition_raw"] = (
        stats["first_bar_of_day"]
        & (stats["p"] < p_umbral)
        & (stats["prev_day_close"] > stats["prev_day_sma"])
    ).astype(float)
    return out


def generate_signals(df, p_umbral, sma_n, hold_bars):
    stats = _prev_day_stats(df, sma_n)

    first_bar_of_day = stats["first_bar_of_day"].to_numpy()
    p = stats["p"].to_numpy()
    prev_day_close = stats["prev_day_close"].to_numpy()
    prev_day_min = stats["prev_day_min"].to_numpy()
    prev_day_max = stats["prev_day_max"].to_numpy()
    prev_day_sma = stats["prev_day_sma"].to_numpy()
    close = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    valid = (
        first_bar_of_day
        & ~np.isnan(p)
        & ~np.isnan(prev_day_sma)
        & ~np.isnan(prev_day_max)
        & ~np.isnan(prev_day_min)
        & (p < p_umbral)
        & (prev_day_close > prev_day_sma)
    )

    in_position = False
    bars_held = 0
    exit_floor = -np.inf  # min_D del día que disparó la entrada en curso

    for i in range(n):
        if not in_position:
            if valid[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
                exit_floor = prev_day_min[i]
        else:
            bars_held += 1
            if bars_held >= hold_bars or close[i] < exit_floor:
                exits[i] = True
                in_position = False
                exit_floor = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits