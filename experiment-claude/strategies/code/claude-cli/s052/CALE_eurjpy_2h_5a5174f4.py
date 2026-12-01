import pandas as pd

PARAM_SPACE = {
    "sma_period": (60, 200, "int"),
    "friday_ret_threshold": (0.05, 0.5, "float"),
    "atr_period": (5, 30, "int"),
    "atr_mult": (0.5, 3.0, "float"),
}

# Horas fijas del calendario de mercado (UTC), no son hipótesis a optimizar:
# el FX cierra el viernes hacia las 22:00 UTC (última vela de 2h completa
# entorno a las 20:00-22:00) y la sesión europea del lunes cierra hacia las
# 16:00 UTC. Se leen del propio timestamp de la barra ya cerrada, nunca de
# una barra futura ni de un agregado de la serie de precios.
_FRIDAY_ENTRY_HOUR = 20
_MONDAY_EXIT_HOUR = 16


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_period, min_periods=atr_period).mean()


def indicators(df, sma_period, friday_ret_threshold, atr_period, atr_mult):
    dow = df.index.dayofweek
    hour = df.index.hour

    day_key = pd.Series(df.index.normalize(), index=df.index)
    is_first_bar_of_day = day_key != day_key.shift(1)

    is_friday = dow == 4
    is_monday = dow == 0

    # Apertura de la primera vela de 2h del viernes, propagada hacia
    # adelante durante toda la sesión del viernes (solo datos pasados).
    friday_open = df["open"].where(is_first_bar_of_day & is_friday).ffill()
    friday_return = df["close"] / friday_open - 1.0

    # Cierre de la última vela observada el jueves, propagado hacia
    # adelante hasta que llegue el próximo jueves.
    thursday_close = df["close"].where(dow == 3).ffill()

    sma = df["close"].rolling(sma_period, min_periods=sma_period).mean()
    atr = _atr(df, atr_period)

    is_friday_entry_bar = is_friday & (hour == _FRIDAY_ENTRY_HOUR)
    is_monday_exit_bar = is_monday & (hour == _MONDAY_EXIT_HOUR)

    weakness = (df["close"] < thursday_close) & (
        friday_return < -friday_ret_threshold / 100.0
    )
    trend_ok = df["close"] > sma

    entry_signal = is_friday_entry_bar & weakness & trend_ok

    entry_price = df["close"].where(entry_signal).ffill()
    entry_atr = atr.where(entry_signal).ffill()
    stop_level = entry_price - atr_mult * entry_atr

    out = pd.DataFrame(index=df.index)
    out["friday_return_pct"] = friday_return * 100.0
    out["thursday_close"] = thursday_close
    out["sma"] = sma
    out["atr"] = atr
    out["is_friday_entry_bar"] = is_friday_entry_bar
    out["is_monday_exit_bar"] = is_monday_exit_bar
    out["entry_signal"] = entry_signal
    out["stop_level"] = stop_level
    return out


def generate_signals(df, sma_period, friday_ret_threshold, atr_period, atr_mult):
    ind = indicators(df, sma_period, friday_ret_threshold, atr_period, atr_mult)

    entries = ind["entry_signal"].fillna(False).astype(bool)

    monday_exit = ind["is_monday_exit_bar"].fillna(False)
    stop_hit = (df["low"] < ind["stop_level"]).fillna(False)

    # Evita que la misma barra de entrada dispare a la vez el stop.
    exits = ((monday_exit | stop_hit) & ~entries).astype(bool)

    return entries, exits