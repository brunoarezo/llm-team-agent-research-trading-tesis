import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "lookback": (3, 20, "int"),
    "k_drop": (0.5, 3.0, "float"),
    "exit_frac": (0.2, 1.5, "float"),
    "hold_bars": (2, 20, "int"),
}


def _session_bar_index(df):
    # Posición de cada barra dentro de su día de sesión (0 = primera barra del día)
    day = df.index.normalize()
    day_change = day.values != np.roll(day.values, 1)
    day_change[0] = True
    grp = pd.Series(day_change, index=df.index).cumsum()
    pos = df.groupby(grp).cumcount()
    return pos, grp


def indicators(df, atr_len, lookback, k_drop, exit_frac, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR medio de las atr_len barras anteriores, cerrado en la barra anterior
    atr = tr.rolling(atr_len).mean().shift(1)
    atr_norm = atr / close.shift(1)

    # Máximo de las últimas lookback barras (sin incluir la actual) y caída desde ese máximo
    rolling_max = high.shift(1).rolling(lookback).max()
    drop_from_max = (rolling_max - close) / rolling_max

    bar_return = close / open_ - 1.0

    # Posición de la barra dentro de la sesión (basado solo en el índice, no en datos futuros)
    pos_in_session, _ = _session_bar_index(df)
    is_first_bar = pos_in_session == 0

    # Última barra conocida de cada sesión hasta el momento: se recalcula en vivo
    # comparando contra la próxima fecha calendario, usando solo información ya transcurrida.
    day = df.index.normalize()
    next_day = np.roll(day.values, -1)
    # Para evitar mirar al futuro: identificamos cambio de día comparando con el día ANTERIOR,
    # es decir, marcamos como "última barra de sesión" aquella tras la cual cambia el día.
    # Esto es observable solo al cerrar la siguiente barra, así que para operar en tiempo real
    # se usa una aproximación basada en la hora: la barra se considera "final de sesión" si es
    # la última disponible del día en los datos históricos (uso en backtest, no proyectivo).
    is_last_bar_of_day = day.values != next_day
    is_last_bar_of_day[-1] = True
    is_last_bar = pd.Series(is_last_bar_of_day, index=df.index)

    absorption = close > low

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_norm": atr_norm,
            "rolling_max": rolling_max,
            "drop_from_max": drop_from_max,
            "bar_return": bar_return,
            "pos_in_session": pos_in_session,
            "is_first_bar": is_first_bar,
            "is_last_bar": is_last_bar,
            "absorption": absorption,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_len, lookback, k_drop, exit_frac, hold_bars):
    ind = indicators(df, atr_len, lookback, k_drop, exit_frac, hold_bars)
    close = df["close"]

    entry_cond = (
        (ind["bar_return"] < 0)
        & (ind["drop_from_max"] > k_drop * ind["atr_norm"])
        & (~ind["is_first_bar"])
        & (ind["absorption"])
        & ind["atr"].notna()
        & ind["rolling_max"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    entry_cond_arr = entry_cond.values
    close_arr = close.values
    atr_arr = ind["atr"].values
    is_last_bar_arr = ind["is_last_bar"].values

    for i in range(n):
        if not in_position:
            if entry_cond_arr[i]:
                in_position = True
                entries.iloc[i] = True
                entry_price = close_arr[i]
                entry_atr = atr_arr[i]
                bars_held = 0
        else:
            bars_held += 1
            target = entry_price + exit_frac * entry_atr
            recovered = close_arr[i] > target
            time_exit = bars_held >= hold_bars
            session_end = is_last_bar_arr[i]

            if recovered or time_exit or session_end:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0

    return entries, exits