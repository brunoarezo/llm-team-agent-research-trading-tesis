import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_max": (-0.04, 0.04, "float"),
    "hold_bars": (4, 48, "int"),
    "tp_atr": (0.5, 6.0, "float"),
    "atr_n": (5, 40, "int"),
}


def indicators(df, ret_max, hold_bars, tp_atr, atr_n):
    # ret_max, hold_bars y tp_atr no intervienen en el cálculo de estos
    # indicadores continuos (afectan a las señales en generate_signals),
    # pero se declaran explícitamente para respetar el contrato.
    weekday = pd.Series(df.index.dayofweek, index=df.index)
    prev_weekday = weekday.shift(1)

    # Primera barra de 2h del lunes: transición desde un día distinto de lunes.
    monday_first = (weekday == 0) & (prev_weekday != 0)

    # Identificador de semana operativa: se incrementa en cada arranque de lunes.
    week_num = monday_first.cumsum()

    tmp = pd.DataFrame({"week_num": week_num, "open": df["open"], "close": df["close"]})
    grp = tmp.groupby("week_num").agg(w_open=("open", "first"), w_close=("close", "last"))
    grp = grp.sort_index()

    # Retorno de cada semana completa (apertura del lunes vs cierre final de esa semana).
    grp_ret = (grp["w_close"] - grp["w_open"]) / grp["w_open"]

    # Desplazado una semana: en la semana actual solo se conoce el retorno
    # de la semana YA CERRADA anterior, nunca el de la propia semana en curso.
    prev_ret_by_week = grp_ret.shift(1)
    prev_week_ret = pd.Series(week_num.map(prev_ret_by_week), index=df.index)

    # ATR clásico (rolling hacia atrás, sin ninguna ventana centrada ni futura).
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["prev_week_ret"] = prev_week_ret
    out["atr"] = atr
    out["monday_first"] = monday_first.astype(float)
    return out


def generate_signals(df, ret_max, hold_bars, tp_atr, atr_n):
    ind = indicators(df, ret_max, hold_bars, tp_atr, atr_n)

    monday_first = ind["monday_first"] > 0.5
    prev_week_ret = ind["prev_week_ret"]
    atr = ind["atr"]

    # Entrada: apertura de la primera barra de 2h del lunes, condicionada a que
    # el retorno de la semana anterior COMPLETA sea negativo o menor que ret_max.
    entries = monday_first & prev_week_ret.notna() & (prev_week_ret < ret_max)
    entries = entries.fillna(False)

    n = len(df)
    opens = df["open"].to_numpy(dtype=float)
    closes = df["close"].to_numpy(dtype=float)
    atr_vals = atr.to_numpy(dtype=float)
    entries_arr = entries.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    entry_price = 0.0
    entry_atr = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_pos:
            bars_in_trade += 1
            price_now = closes[i]
            ret = (price_now - entry_price) / entry_price if entry_price != 0 else 0.0

            if entry_price != 0 and not np.isnan(entry_atr):
                tp_ret = tp_atr * entry_atr / entry_price
            else:
                tp_ret = np.inf

            if bars_in_trade >= hold_bars or ret >= tp_ret:
                exits_arr[i] = True
                in_pos = False

        if (not in_pos) and entries_arr[i]:
            in_pos = True
            entry_price = opens[i]
            entry_atr = atr_vals[i]
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits