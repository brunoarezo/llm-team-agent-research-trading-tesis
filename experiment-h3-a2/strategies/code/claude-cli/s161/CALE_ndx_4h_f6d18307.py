import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (0, 4, "int"),
    "n_prev": (3, 20, "int"),
    "umbral_debil": (0.5, 3.0, "float"),
    "n_trend": (10, 60, "int"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, dia_entrada, n_prev, umbral_debil, n_trend, hold_bars):
    close = df["close"]

    ret_bar = close.pct_change()
    ret_acum_prev = ret_bar.rolling(n_prev).sum()
    std_bar = ret_bar.rolling(100).std()
    ma_trend = close.rolling(n_trend).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index).astype(float)

    fecha = pd.Series(df.index.date, index=df.index)
    es_primera_barra_dia = fecha.ne(fecha.shift(1)).astype(float)

    out = pd.DataFrame(
        {
            "ret_bar": ret_bar,
            "ret_acum_prev": ret_acum_prev,
            "std_bar": std_bar,
            "ma_trend": ma_trend,
            "dow": dow,
            "es_primera_barra_dia": es_primera_barra_dia,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_entrada, n_prev, umbral_debil, n_trend, hold_bars):
    ind = indicators(df, dia_entrada, n_prev, umbral_debil, n_trend, hold_bars)
    close = df["close"]

    cond_dia = (ind["dow"] == dia_entrada) & (ind["es_primera_barra_dia"] > 0.5)
    cond_debil = (ind["ret_acum_prev"] < 0) & (
        ind["ret_acum_prev"] < -umbral_debil * ind["std_bar"]
    )
    cond_tendencia = close > ind["ma_trend"]

    entry_signal = (cond_dia & cond_debil & cond_tendencia).fillna(False)

    n = len(df)
    close_vals = close.values
    std_vals = ind["std_bar"].values
    entry_signal_vals = entry_signal.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal_vals[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
        else:
            bars_held = i - entry_idx
            ret_pos = (close_vals[i] / entry_price) - 1.0 if entry_price else 0.0
            std_i = std_vals[i]
            take_profit = (not np.isnan(std_i)) and (
                ret_pos > umbral_debil * 2.0 * std_i
            )
            time_exit = bars_held >= hold_bars

            if take_profit or time_exit:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits