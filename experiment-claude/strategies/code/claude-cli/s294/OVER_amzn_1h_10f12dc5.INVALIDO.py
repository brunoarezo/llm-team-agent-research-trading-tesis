import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (5, 30, "int"),        # nro. de cierres diarios para la media móvil de referencia
    "atr_n": (5, 30, "int"),        # ventana del ATR reciente
    "atr_mult": (1.0, 3.0, "float"),# múltiplo máximo del ATR reciente vs su mediana histórica
    "hold_bars": (1, 20, "int"),    # barras horarias a mantener dentro de la sesión del lunes
    "tp_pct": (0.005, 0.05, "float"),# take-profit acumulado desde la entrada
}


def _daily_helpers(df):
    """Construye series diarias (causales) reutilizadas por indicators() y generate_signals()."""
    date_key = pd.Series(df.index.date, index=df.index)

    # Cierre final de cada día: para un día ya transcurrido es información pasada legítima;
    # para el día en curso solo se usa en la barra que ES la última del día (contemporánea).
    daily_close = df.groupby(date_key)["close"].last()

    # Cierre del día hábil anterior, mapeado a cada barra por su fecha.
    prev_daily_close = daily_close.shift(1)
    prev_close_mapped = date_key.map(prev_daily_close)

    return date_key, daily_close, prev_close_mapped


def _week_flags(df):
    """Marca la última barra del último día hábil de cada semana (Viernes u otro si hay feriado)."""
    idx = df.index
    iso = idx.isocalendar()
    week_key = iso["year"].astype(np.int64) * 100 + iso["week"].astype(np.int64)
    dow = pd.Series(idx.dayofweek, index=idx)

    max_dow_per_week = dow.groupby(week_key).transform("max")
    last_dow_of_week = dow == max_dow_per_week

    date_key = pd.Series(idx.date, index=idx)
    hour = pd.Series(idx.hour, index=idx)
    max_hour_per_day = hour.groupby(date_key).transform("max")
    last_bar_of_day = hour == max_hour_per_day

    return last_dow_of_week & last_bar_of_day


def indicators(df, sma_n, atr_n, atr_mult, hold_bars, tp_pct):
    date_key, daily_close, prev_close_mapped = _daily_helpers(df)

    sma_daily = daily_close.rolling(sma_n, min_periods=sma_n).mean()
    sma_mapped = date_key.map(sma_daily)

    prev_bar_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_bar_close).abs(),
            (df["low"] - prev_bar_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_recent = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_long_median = atr_recent.expanding(min_periods=atr_n).median()
    atr_ratio = atr_recent / atr_long_median

    session_return = df["close"] / prev_close_mapped - 1.0

    trigger_bar = _week_flags(df)

    out = pd.DataFrame(index=df.index)
    out["daily_sma"] = sma_mapped
    out["atr_recent"] = atr_recent
    out["atr_long_median"] = atr_long_median
    out["atr_ratio"] = atr_ratio
    out["session_return"] = session_return
    out["is_week_close_bar"] = trigger_bar.astype(float)
    out["atr_mult_threshold"] = float(atr_mult)
    out["hold_bars_param"] = float(hold_bars)
    out["tp_pct_param"] = float(tp_pct)
    return out


def generate_signals(df, sma_n, atr_n, atr_mult, hold_bars, tp_pct):
    ind = indicators(df, sma_n, atr_n, atr_mult, hold_bars, tp_pct)

    trigger_bar = ind["is_week_close_bar"] > 0.5
    weak_close = df["close"] < ind["daily_sma"]
    weak_session = ind["session_return"] < 0.0
    calm_vol = ind["atr_ratio"] <= atr_mult

    candidate = trigger_bar & weak_close & weak_session & calm_vol
    candidate = candidate.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].values
    candidate_vals = candidate.values

    in_position = False
    entry_price = 0.0
    bars_held = 0

    entries_vals = entries.values
    exits_vals = exits.values

    for i in range(n):
        if in_position:
            bars_held += 1
            ret = close_vals[i] / entry_price - 1.0
            if ret > tp_pct or bars_held >= hold_bars:
                exits_vals[i] = True
                in_position = False
        else:
            if candidate_vals[i]:
                entries_vals[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_held = 0

    return entries, exits