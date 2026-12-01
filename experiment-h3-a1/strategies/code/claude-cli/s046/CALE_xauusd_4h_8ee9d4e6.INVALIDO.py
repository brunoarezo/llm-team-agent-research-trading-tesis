import pandas as pd
import numpy as np

PARAM_SPACE = {
    "down_n": (1, 5, "int"),
    "ma_n": (5, 50, "int"),
    "hold_bars": (1, 15, "int"),
}


def indicators(df, down_n, ma_n, hold_bars):
    close = df["close"]

    # Media móvil causal calculada sobre las barras de 4h (rolling estándar,
    # sin center, usa solo datos hasta la barra actual).
    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    # Día calendario de cada barra, según la hora del propio índice.
    day_key = pd.Series(df.index.normalize(), index=df.index)

    # Cierre diario agregado: resample agrupa cada día calendario usando
    # exclusivamente las barras de 4h cuyo timestamp cae dentro de ese día,
    # es decir, solo barras que ya cerraron. No hay mirada al futuro porque
    # el valor de un día D solo puede depender de las barras fechadas en D.
    daily_close = close.resample("1D").last()

    # Día bajista: cierre diario por debajo del cierre diario anterior.
    daily_down = daily_close.diff() < 0

    # Racha de días bajistas consecutivos que terminan (incluyen) ese día.
    grp = (daily_down != daily_down.shift()).cumsum()
    daily_streak = daily_down.groupby(grp).cumcount() + 1
    daily_streak = daily_streak.where(daily_down, 0)

    # Para evaluar la primera barra de un día D solo puede usarse la racha
    # cerrada del día D-1 (el único ya completado). Se desplaza un día.
    daily_streak_prev = daily_streak.shift(1)

    # Mapear el valor diario (ya desplazado) a cada barra de 4h según su día.
    streak_mapped = daily_streak_prev.reindex(day_key.values)
    streak_mapped.index = df.index
    streak_mapped = streak_mapped.fillna(0.0)

    dist_to_ma = close - ma
    dow = pd.Series(df.index.dayofweek, index=df.index)

    is_new_day = day_key != day_key.shift(1)
    is_wed_first_bar = (dow == 2) & is_new_day

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["dist_to_ma"] = dist_to_ma
    out["daily_streak_prev"] = streak_mapped
    out["is_wed_first_bar"] = is_wed_first_bar.astype(int)
    return out


def generate_signals(df, down_n, ma_n, hold_bars):
    ind = indicators(df, down_n=down_n, ma_n=ma_n, hold_bars=hold_bars)

    close = df["close"]
    ma = ind["ma"]
    streak = ind["daily_streak_prev"]
    is_wed_first_bar = ind["is_wed_first_bar"].astype(bool)

    entry_condition = (
        is_wed_first_bar
        & (streak >= down_n)
        & (close < ma)
        & ma.notna()
    ).to_numpy()

    close_vals = close.to_numpy()
    ma_vals = ma.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1
    for i in range(n):
        if not in_position:
            if entry_condition[i]:
                entries[i] = True
                in_position = True
                entry_i = i
        else:
            bars_held = i - entry_i
            ma_ok = not np.isnan(ma_vals[i])
            cross_above = ma_ok and (close_vals[i] > ma_vals[i])
            if bars_held >= hold_bars or cross_above:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits