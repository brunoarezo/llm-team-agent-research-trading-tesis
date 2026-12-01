import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 6, "int"),
    "atr_mult": (0.5, 3.5, "float"),
    "ma_n": (10, 50, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_down, atr_mult, ma_n, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)

    # True Range y ATR(14) fijo, tal como especifica la tesis
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    # Barra bajista: cierra por debajo de su apertura y por debajo del cierre previo
    bearish = (close < open_) & (close < prev_close)
    bearish = bearish.fillna(False)

    # Longitud de la racha bajista consecutiva que termina en la barra actual
    group_key = (~bearish).cumsum()
    streak_raw = bearish.groupby(group_key).cumcount() + 1
    streak = streak_raw.where(bearish, 0).astype(float)

    # Rango acumulado de las últimas n_down barras
    roll_high = high.rolling(n_down, min_periods=n_down).max()
    roll_low = low.rolling(n_down, min_periods=n_down).min()
    range_n = roll_high - roll_low

    # Media móvil de referencia
    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    # Apertura de la primera barra de la racha bajista vigente (causal: el
    # primer elemento de un grupo contiguo en el tiempo nunca es futuro)
    streak_start_flag = bearish & (~bearish.shift(1, fill_value=False))
    streak_group = streak_start_flag.cumsum()
    racha_start_open = open_.where(bearish)
    racha_start_open = racha_start_open.groupby(streak_group).transform("first")
    racha_start_open = racha_start_open.where(bearish)
    racha_start_open_ff = racha_start_open.ffill()

    out = pd.DataFrame(
        {
            "atr14": atr14,
            "bearish": bearish.astype(float),
            "streak": streak,
            "range_n": range_n,
            "ma": ma,
            "racha_start_open": racha_start_open_ff,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_down, atr_mult, ma_n, hold_max):
    ind = indicators(df, n_down, atr_mult, ma_n, hold_max)
    close = df["close"]

    streak_ok = ind["streak"] >= n_down
    range_ok = ind["range_n"] > (atr_mult * ind["atr14"])
    below_ma = close < ind["ma"]

    entries = (streak_ok & range_ok & below_ma).fillna(False)

    # Barras transcurridas desde la última señal de entrada (causal: solo usa
    # información hasta la barra actual)
    n = len(df)
    positions = np.arange(n)
    entry_positions = np.where(entries.to_numpy(), positions, np.nan)
    last_entry_pos = pd.Series(entry_positions, index=df.index).ffill()
    bars_since_entry = positions - last_entry_pos.to_numpy()
    hold_exceeded = pd.Series(
        np.where(np.isnan(last_entry_pos.to_numpy()), False, bars_since_entry >= hold_max),
        index=df.index,
    )

    exit_racha = (close > ind["racha_start_open"]).fillna(False)
    exit_ma = (close > ind["ma"]).fillna(False)

    exits = (exit_racha | exit_ma | hold_exceeded).fillna(False)

    return entries, exits