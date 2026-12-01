import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dow_entry": (0, 4, "int"),
    "hold_bars": (3, 15, "int"),
    "min_move": (0.1, 1.5, "float"),
    "atr_window": (5, 30, "int"),
}


def indicators(df, dow_entry, hold_bars, min_move, atr_window):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # True range y ATR, usando solo información hasta la barra anterior
    # (shift(1) adicional) para que al evaluar la barra de entrada el ATR
    # ya esté completamente materializado.
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_window, min_periods=atr_window).mean().shift(1)
    atr_pct = atr / prev_close

    # Fecha calendario de cada barra, para agrupar por día hábil.
    date_key = pd.Series(df.index.date, index=df.index)
    is_first_bar = (date_key != date_key.shift(1)).astype(int)
    is_first_bar.iloc[0] = 0  # no hay día anterior completo para la primera barra

    # Cierre diario y retorno día a día, solo con información ya cerrada.
    daily_close = close.groupby(date_key).last()
    daily_ret = (daily_close - daily_close.shift(1)) / daily_close.shift(1)
    # retorno del día anterior visto desde el primer día de hoy:
    prev_day_ret_by_date = daily_ret.shift(1)
    prev_day_ret = date_key.map(prev_day_ret_by_date)
    prev_day_ret.index = df.index

    dow = pd.Series(df.index.dayofweek, index=df.index)

    # Referencia de salida: máximo del rango alto de las atr_window barras
    # previas a la barra actual (sin incluirla).
    ref_max = high.rolling(atr_window, min_periods=atr_window).max().shift(1)

    out = pd.DataFrame(
        {
            "atr_pct": atr_pct,
            "prev_day_ret": prev_day_ret,
            "is_first_bar": is_first_bar,
            "dow": dow,
            "ref_max": ref_max,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dow_entry, hold_bars, min_move, atr_window):
    ind = indicators(df, dow_entry, hold_bars, min_move, atr_window)

    prev_day_ret = ind["prev_day_ret"]
    atr_pct = ind["atr_pct"]
    is_first_bar = ind["is_first_bar"] == 1
    dow_match = ind["dow"] == dow_entry
    ref_max = ind["ref_max"]
    close = df["close"]

    valid = prev_day_ret.notna() & atr_pct.notna() & ref_max.notna()

    entry_condition = (
        is_first_bar
        & dow_match
        & valid
        & (prev_day_ret < 0)
        & (prev_day_ret.abs() > (min_move * atr_pct))
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entry_condition.to_numpy())
    close_vals = close.to_numpy()
    ref_max_vals = ref_max.to_numpy()

    in_position_until = -1
    for pos in entry_positions:
        if pos <= in_position_until:
            # ya hay una posición abierta de una entrada anterior
            continue

        entries.iloc[pos] = True
        ref = ref_max_vals[pos]

        exit_pos = min(pos + hold_bars, n - 1)
        for j in range(pos + 1, min(pos + hold_bars, n - 1) + 1):
            if not np.isnan(ref) and close_vals[j] > ref:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True
        in_position_until = exit_pos

    return entries, exits