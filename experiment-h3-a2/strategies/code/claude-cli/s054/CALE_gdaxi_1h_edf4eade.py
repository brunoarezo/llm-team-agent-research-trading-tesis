import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "drop_threshold": (0.1, 0.6, "float"),
    "vol_lookback_weeks": (4, 20, "int"),
    "stop_mult": (1.0, 3.5, "float"),
    "target_mult": (0.5, 3.0, "float"),
}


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


def indicators(df, atr_period, drop_threshold, vol_lookback_weeks, stop_mult, target_mult):
    weekday = df.index.weekday  # Monday=0 ... Sunday=6
    hour = df.index.hour

    is_friday_1600 = pd.Series((weekday == 4) & (hour == 16), index=df.index)
    is_monday_1000 = pd.Series((weekday == 0) & (hour == 10), index=df.index)

    atr = _atr(df, atr_period)

    # Ancla del viernes a las 12:00, propagada SOLO hacia adelante (ffill usa pasado,
    # nunca futuro) y con limit=4 para que no se filtre más allá de la tarde del viernes
    # (12,13,14,15,16h) ni contamine la semana siguiente.
    anchor_1200 = df["close"].where((weekday == 4) & (hour == 12))
    close_1200_friday = anchor_1200.ffill(limit=4)
    diff_from_1200_friday = df["close"] - close_1200_friday
    ret_from_1200_friday = diff_from_1200_friday / close_1200_friday

    # Volumen acumulado de las 4 últimas barras horarias (ventana móvil causal, válida
    # en CUALQUIER fila: solo usa la barra actual y las 3 anteriores, nunca el futuro).
    vol_4h = df["volume"].rolling(4, min_periods=4).sum()

    # Se muestrea ese volumen únicamente en los cierres de viernes 16:00.
    vol_1316_friday = vol_4h.where(is_friday_1600)
    friday_only = vol_1316_friday.dropna()

    # Mediana de las N semanas ANTERIORES: shift(1) excluye la semana actual y el
    # rolling().median() solo mira hacia atrás en esa subserie ya desplazada, así que
    # el valor de la semana N depende solo de las semanas N-1 ... N-vol_lookback_weeks.
    min_p = max(2, vol_lookback_weeks // 2)
    median_prior_fridays = friday_only.shift(1).rolling(
        vol_lookback_weeks, min_periods=min_p
    ).median()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["diff_from_1200_friday"] = diff_from_1200_friday
    out["ret_from_1200_friday"] = ret_from_1200_friday
    out["vol_1316_current"] = vol_1316_friday.reindex(df.index)
    out["vol_1316_median_prior_weeks"] = median_prior_fridays.reindex(df.index)
    out["stop_distance"] = stop_mult * atr
    out["target_distance"] = target_mult * atr
    out["is_friday_1600"] = is_friday_1600
    out["is_monday_1000"] = is_monday_1000
    return out


def generate_signals(df, atr_period, drop_threshold, vol_lookback_weeks, stop_mult, target_mult):
    ind = indicators(df, atr_period, drop_threshold, vol_lookback_weeks, stop_mult, target_mult)

    atr = ind["atr"]
    is_friday_1600 = ind["is_friday_1600"].fillna(False).astype(bool)
    is_monday_1000 = ind["is_monday_1000"].fillna(False).astype(bool)

    weak_selloff = ind["diff_from_1200_friday"] < (-drop_threshold * atr)
    vol_confirms = ind["vol_1316_current"] > ind["vol_1316_median_prior_weeks"]

    entries = is_friday_1600 & weak_selloff.fillna(False) & vol_confirms.fillna(False)
    entries = entries.fillna(False).astype(bool)

    # Precio y ATR de entrada propagados hacia adelante SOLO con datos pasados
    # (ffill nunca usa el futuro): permite comparar el precio de cada barra
    # posterior contra el nivel fijado en el momento de la entrada.
    entry_price = df["close"].where(entries).ffill()
    entry_atr = atr.where(entries).ffill()

    stop_price = entry_price - stop_mult * entry_atr
    target_price = entry_price + target_mult * entry_atr

    exit_stop = df["close"] < stop_price
    exit_target = df["close"] > target_price
    exit_time = is_monday_1000

    exits = (exit_stop | exit_target | exit_time)
    exits = exits.fillna(False).astype(bool)

    return entries, exits