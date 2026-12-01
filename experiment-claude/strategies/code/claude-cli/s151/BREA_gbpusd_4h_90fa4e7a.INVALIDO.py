import pandas as pd

PARAM_SPACE = {
    "comp_n": (5, 40, "int"),
    "comp_ratio": (0.2, 0.9, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "salida_n": (5, 40, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, comp_n, comp_ratio, vol_mult, salida_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Rango de las comp_n barras PREVIAS a la actual (excluye la barra en curso).
    roll_high = high.rolling(comp_n).max()
    roll_low = low.rolling(comp_n).min()
    range_comp = (roll_high - roll_low).shift(1)

    # Mediana histórica de ese mismo rango sobre las últimas 200 lecturas
    # (todas ellas ya excluyen la barra actual porque range_comp está desplazado).
    median_range_200 = range_comp.rolling(200, min_periods=50).median()
    comp_threshold = comp_ratio * median_range_200

    # Nivel de ruptura: máximo de las comp_n barras previas (no incluye la actual).
    breakout_level = high.rolling(comp_n).max().shift(1)

    # Volumen de tics medio de las 50 barras previas (no incluye la actual).
    vol_avg = volume.rolling(50, min_periods=10).mean().shift(1)
    vol_threshold = vol_mult * vol_avg

    # Media móvil de salida (causal: usa la barra actual y anteriores, sin adelanto).
    exit_ma = close.rolling(salida_n).mean()

    out = pd.DataFrame(
        {
            "range_comp": range_comp,
            "median_range_200": median_range_200,
            "comp_threshold": comp_threshold,
            "breakout_level": breakout_level,
            "vol_avg": vol_avg,
            "vol_threshold": vol_threshold,
            "exit_ma": exit_ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, comp_n, comp_ratio, vol_mult, salida_n, hold_max):
    ind = indicators(df, comp_n, comp_ratio, vol_mult, salida_n, hold_max)
    close = df["close"]
    volume = df["volume"]

    compression = ind["range_comp"] < ind["comp_threshold"]
    breakout = close > ind["breakout_level"]
    vol_confirm = volume > ind["vol_threshold"]

    entries = (compression & breakout & vol_confirm).fillna(False)

    # Salida por cruce bajista de la media móvil de salida.
    ma_exit = (close < ind["exit_ma"]).fillna(False)

    # Salida por tiempo máximo en la posición (hold_max barras desde la entrada).
    entry_groups = entries.cumsum()
    bars_since_entry = entries.groupby(entry_groups).cumcount()
    hold_exit = (entry_groups > 0) & (bars_since_entry >= hold_max)

    exits = (ma_exit | hold_exit).fillna(False)

    return entries, exits