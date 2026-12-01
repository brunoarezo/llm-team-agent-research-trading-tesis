import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "ret_threshold": (0.5, 3.0, "float"),
    "hold_bars": (1, 10, "int"),
    "take_atr": (0.5, 3.0, "float"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, atr_n, ret_threshold, hold_bars, take_atr):
    atr = _atr(df, atr_n)

    weekday = pd.Series(df.index.weekday, index=df.index)
    is_friday = weekday == 4

    # Último cierre de jueves, propagado hacia adelante SOLO con datos ya
    # conocidos (ffill nunca mira al futuro, a diferencia de bfill).
    thursday_close_raw = df["close"].where(weekday == 3)
    thursday_close = thursday_close_raw.ffill()

    # "¿Es la última barra 4h antes del fin de semana?" se decide con
    # aritmética de calendario sobre el propio timestamp de la barra actual
    # (idx + 4h), no consultando la fila siguiente del DataFrame: por tanto
    # no usa información futura del precio, solo el reloj ya conocido en t.
    next_ts = df.index + pd.Timedelta(hours=4)
    next_is_weekend = pd.Series(next_ts.weekday, index=df.index) >= 5
    is_friday_last_bar = is_friday & next_is_weekend

    friday_ret_price = df["close"] - thursday_close
    friday_ret_atr = friday_ret_price / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["thursday_close"] = thursday_close
    out["is_friday_last_bar"] = is_friday_last_bar.astype(float)
    out["friday_ret_price"] = friday_ret_price
    out["friday_ret_atr"] = friday_ret_atr
    return out


def generate_signals(df, atr_n, ret_threshold, hold_bars, take_atr):
    ind = indicators(df, atr_n, ret_threshold, hold_bars, take_atr)
    atr = ind["atr"]
    is_friday_last_bar = ind["is_friday_last_bar"] > 0.5
    friday_ret_atr = ind["friday_ret_atr"]

    # Señal cruda: última barra 4h del viernes con sesión de liquidación
    # (retorno acumulado desde el cierre del jueves por debajo de
    # -ret_threshold * ATR). Todo calculado con barras ya cerradas.
    entry_raw = is_friday_last_bar & (friday_ret_atr < -ret_threshold) & atr.notna()

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    atr_vals = atr.to_numpy()
    entry_raw_vals = entry_raw.to_numpy()

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            take_profit_hit = (not np.isnan(entry_atr)) and (
                close[i] - entry_price > take_atr * entry_atr
            )
            time_hit = bars_in_trade >= hold_bars
            if take_profit_hit or time_hit:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_in_trade = 0
            continue

        if entry_raw_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_price = close[i]
            entry_atr = atr_vals[i]
            bars_in_trade = 0

    return entries.astype(bool), exits.astype(bool)