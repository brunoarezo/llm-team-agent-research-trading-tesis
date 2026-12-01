import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_semana_entrada": (0, 4, "int"),
    "umbral_retorno": (-0.01, 0.01, "float"),
    "hold_bars": (2, 12, "int"),
    "bars_por_dia": (3, 8, "int"),
}


def indicators(df, dia_semana_entrada, umbral_retorno, hold_bars, bars_por_dia):
    close = df["close"]

    dow = pd.Series(df.index.dayofweek, index=df.index)

    # Retorno del dia habil anterior completo (ya cerrado), aproximado
    # usando un desplazamiento de bars_por_dia barras intradia hacia atras.
    prev_day_close = close.shift(bars_por_dia)
    prev_day_open_ref = close.shift(2 * bars_por_dia)
    prev_day_return = (prev_day_close - prev_day_open_ref) / prev_day_open_ref

    is_first_bar_of_day = dow != dow.shift(1)

    out = pd.DataFrame(index=df.index)
    out["dow"] = dow
    out["prev_day_return"] = prev_day_return
    out["is_first_bar_of_day"] = is_first_bar_of_day.astype(float)
    return out


def generate_signals(df, dia_semana_entrada, umbral_retorno, hold_bars, bars_por_dia):
    ind = indicators(df, dia_semana_entrada, umbral_retorno, hold_bars, bars_por_dia)

    dow = ind["dow"]
    prev_day_return = ind["prev_day_return"]
    is_first_bar_of_day = ind["is_first_bar_of_day"] == 1.0

    entries = (
        is_first_bar_of_day
        & (dow == dia_semana_entrada)
        & (prev_day_return < umbral_retorno)
    ).fillna(False)

    entry_positions = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    exit_positions = entry_positions + hold_bars
    valid = exit_positions < n
    exits.iloc[exit_positions[valid]] = True

    return entries, exits