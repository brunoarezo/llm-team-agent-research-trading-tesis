import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hold_bars": (3, 45, "int"),
    "r_max": (-0.03, 0.03, "float"),
    "atr_period": (5, 30, "int"),
    "stop_mult": (0.5, 4.0, "float"),
}


def _week_start(df):
    """Timestamp del lunes (00:00) de la semana calendario a la que
    pertenece cada barra. Se calcula solo con el índice de fecha de la
    propia barra (información ya disponible en el momento de la barra),
    nunca con datos de barras futuras."""
    idx = df.index
    ws = idx.normalize() - pd.to_timedelta(idx.dayofweek, unit="D")
    return pd.Series(ws, index=idx)


def indicators(df, hold_bars, r_max, atr_period, stop_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    week_start = _week_start(df)

    # Resumen por semana: apertura (primer open) y cierre (último close)
    # de cada semana. Al usarlo desplazado una semana (shift(1)) solo se
    # entrega, para cada barra, el retorno de la semana ANTERIOR ya
    # cerrada por completo -- nunca el de la semana en curso.
    weekly = (
        df.assign(_wk=week_start)
        .groupby("_wk")
        .agg(week_open=("open", "first"), week_close=("close", "last"))
    )
    weekly["week_return"] = weekly["week_close"] / weekly["week_open"] - 1.0
    weekly["prev_week_return"] = weekly["week_return"].shift(1)

    prev_week_return = week_start.map(weekly["prev_week_return"])
    is_first_bar_of_week = week_start.ne(week_start.shift(1)).astype(float)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["prev_week_return"] = prev_week_return
    out["is_first_bar_of_week"] = is_first_bar_of_week
    # Identificador numérico monótono de la semana (solo para uso interno
    # de la máquina de estados de generate_signals; no aporta información
    # futura, es una función determinista de la propia fecha de la barra).
    out["week_code"] = week_start.values.astype("int64")
    return out


def generate_signals(df, hold_bars, r_max, atr_period, stop_mult):
    ind = indicators(df, hold_bars, r_max, atr_period, stop_mult)

    atr_vals = ind["atr"].values
    prev_ret_vals = ind["prev_week_return"].values
    first_bar_vals = ind["is_first_bar_of_week"].values.astype(bool)
    week_vals = ind["week_code"].values
    close_vals = df["close"].values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    entry_week = None
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            new_week_started = week_vals[i] != entry_week
            atr_i = atr_vals[i]
            deteriorated = (not np.isnan(atr_i)) and (
                close_vals[i] < entry_price - stop_mult * atr_i
            )
            held_enough = bars_since_entry >= hold_bars

            if new_week_started or deteriorated or held_enough:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_week = None
                bars_since_entry = 0

        if not in_position:
            prev_ret = prev_ret_vals[i]
            cond = (
                first_bar_vals[i]
                and (not np.isnan(prev_ret))
                and (prev_ret < r_max)
            )
            if cond:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_week = week_vals[i]
                bars_since_entry = 0

    return entries, exits