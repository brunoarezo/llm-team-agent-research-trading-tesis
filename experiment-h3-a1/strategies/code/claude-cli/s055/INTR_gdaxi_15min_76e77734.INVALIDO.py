import pandas as pd
import numpy as np

PARAM_SPACE = {
    "g_in": (0.05, 1.5, "float"),
    "s_stop": (0.5, 4.0, "float"),
    "atr_period_daily": (5, 30, "int"),
    "atr_period_intraday": (5, 30, "int"),
    "exit_hour": (10.0, 13.0, "float"),
}


def _intraday_atr(df, period):
    """ATR causal sobre barras de 15min (no usa información futura)."""
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=period, min_periods=period).mean()


def indicators(df, g_in, s_stop, atr_period_daily, atr_period_intraday, exit_hour):
    # --- ATR diario aproximado (rango high-low diario), conocido ANTES de
    # que empiece la sesión actual: se usa shift(1) para que el ATR y el
    # cierre previo del día i solo dependan de días < i.
    daily = df.resample("D").agg({"open": "first", "high": "max", "low": "min", "close": "last"}).dropna()
    daily["range"] = daily["high"] - daily["low"]
    daily["atr_daily"] = daily["range"].rolling(window=atr_period_daily, min_periods=atr_period_daily).mean().shift(1)
    daily["prev_close"] = daily["close"].shift(1)
    daily["gap"] = daily["open"] - daily["prev_close"]
    daily["gap_norm"] = daily["gap"] / daily["atr_daily"]

    date_index = df.index.normalize()
    gap = pd.Series(daily["gap"].reindex(date_index).values, index=df.index)
    atr_daily = pd.Series(daily["atr_daily"].reindex(date_index).values, index=df.index)
    gap_norm = pd.Series(daily["gap_norm"].reindex(date_index).values, index=df.index)

    atr_intraday = _intraday_atr(df, atr_period_intraday)

    hours_of_day = df.index.hour + df.index.minute / 60.0
    minutes_to_exit = pd.Series(exit_hour - hours_of_day, index=df.index)

    stop_level = df["close"] - s_stop * atr_intraday

    out = pd.DataFrame(
        {
            "gap": gap,
            "atr_daily": atr_daily,
            "gap_norm": gap_norm,
            "atr_intraday": atr_intraday,
            "stop_level": stop_level,
            "minutes_to_exit": minutes_to_exit,
        },
        index=df.index,
    )
    return out


def generate_signals(df, g_in, s_stop, atr_period_daily, atr_period_intraday, exit_hour):
    ind = indicators(df, g_in, s_stop, atr_period_daily, atr_period_intraday, exit_hour)
    gap_norm_vals = ind["gap_norm"].values
    atr_intraday_vals = ind["atr_intraday"].values

    n = len(df)
    entries = pd.Series(False, index=df.index, dtype=bool)
    exits = pd.Series(False, index=df.index, dtype=bool)

    if n == 0:
        return entries, exits

    day_group = df.groupby(df.index.date)
    cumcount = day_group.cumcount()
    group_sizes = day_group["close"].transform("size")
    first_bar_mask = (cumcount == 0).to_numpy()
    last_bar_mask = (cumcount == (group_sizes - 1)).to_numpy()

    hours_of_day = df.index.hour + df.index.minute / 60.0
    time_exit_mask = (hours_of_day >= exit_hour).to_numpy()

    opens = df["open"].to_numpy()
    closes = df["close"].to_numpy()
    lows = df["low"].to_numpy()

    in_position = False
    entry_stop_level = -np.inf

    for i in range(n):
        if first_bar_mask[i]:
            # Salvaguarda: si por algún motivo seguíamos en posición al
            # empezar una sesión nueva, se cierra antes de evaluar la
            # entrada de hoy (no debería ocurrir por el cierre forzado de
            # última barra, pero se protege por robustez).
            if in_position:
                exits[i] = True
                in_position = False

            g = gap_norm_vals[i]
            bar_bullish = closes[i] > opens[i]
            # Solo lado largo: gap overnight positivo (desequilibrio
            # comprador que hay que ejecutar en la mañana europea)
            # confirmado por una primera barra de cash también alcista.
            if (not np.isnan(g)) and (g > g_in) and bar_bullish:
                entries[i] = True
                in_position = True
                atr_val = atr_intraday_vals[i]
                if np.isnan(atr_val):
                    entry_stop_level = -np.inf
                else:
                    entry_stop_level = closes[i] - s_stop * atr_val
            continue

        if in_position:
            if lows[i] <= entry_stop_level:
                exits[i] = True
                in_position = False
            elif time_exit_mask[i]:
                exits[i] = True
                in_position = False
            elif last_bar_mask[i]:
                exits[i] = True
                in_position = False

    return entries, exits