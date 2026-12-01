import numpy as np
import pandas as pd
import math

PARAM_SPACE = {
    "ret_thr": (0.003, 0.03, "float"),
    "close_pos_thr": (0.1, 0.5, "float"),
    "ma_len": (20, 200, "int"),
    "hold_bars": (2, 12, "int"),
    "tp_atr": (0.5, 4.0, "float"),
}

# ATR lookback usado internamente para la salida por objetivo de precio.
# Es un valor fijo (no un parámetro libre) porque el contrato admite como
# máximo 5 parámetros y los 5 elegidos ya cubren entradas y salidas.
_ATR_N = 14


def _atr(df, n):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def _weekday_features(df, ma_len):
    """Construye, de forma causal, las features del 'viernes anterior'
    disponibles en cada barra (se usan únicamente en la primera barra del
    lunes, que es siempre posterior a que el viernes haya cerrado)."""
    idx = df.index
    date = idx.normalize()
    dow = idx.dayofweek  # lunes=0 ... domingo=6

    close = df["close"]
    sma = close.rolling(ma_len, min_periods=ma_len).mean()

    # Agregados diarios: un valor por día calendario presente en los datos.
    daily_close = close.groupby(date).last()
    daily_high = df["high"].groupby(date).max()
    daily_low = df["low"].groupby(date).min()
    daily_sma = sma.groupby(date).last()
    daily_dow = pd.Series(daily_close.index.dayofweek, index=daily_close.index)

    # Desplazamiento SOLO hacia atrás a nivel diario: la fila de "hoy" pasa a
    # contener la información ya cerrada del día de trading anterior.
    prev_close = daily_close.shift(1)
    prev2_close = daily_close.shift(2)
    prev_high = daily_high.shift(1)
    prev_low = daily_low.shift(1)
    prev_sma = daily_sma.shift(1)
    prev_dow = daily_dow.shift(1)

    fri_ret = (prev_close - prev2_close) / prev2_close
    fri_rng = (prev_high - prev_low).replace(0.0, np.nan)
    fri_close_pos = (prev_close - prev_low) / fri_rng
    fri_was_friday = (prev_dow == 4)
    fri_above_sma = prev_close > prev_sma

    # Se reasigna el valor diario (ya rezagado) a cada barra intradía de ese
    # mismo día calendario; para el lunes esto es el cierre/rango/SMA del
    # viernes, un día completo y ya terminado antes de que abra el lunes.
    ret_fri = pd.Series(fri_ret.reindex(date).to_numpy(), index=idx)
    close_pos_fri = pd.Series(fri_close_pos.reindex(date).to_numpy(), index=idx)
    was_friday = pd.Series(fri_was_friday.reindex(date).to_numpy(), index=idx).fillna(False).astype(bool)
    above_sma = pd.Series(fri_above_sma.reindex(date).to_numpy(), index=idx).fillna(False).astype(bool)

    date_series = pd.Series(date, index=idx)
    is_first_bar_of_day = (date_series != date_series.shift(1)).fillna(True)
    is_monday_open = is_first_bar_of_day & (dow == 0)

    return sma, ret_fri, close_pos_fri, was_friday, above_sma, is_monday_open


def indicators(df, ret_thr, close_pos_thr, ma_len, hold_bars, tp_atr):
    sma, ret_fri, close_pos_fri, was_friday, above_sma, is_monday_open = _weekday_features(df, ma_len)
    atr = _atr(df, _ATR_N)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr"] = atr
    out["fri_ret"] = ret_fri
    out["fri_close_pos"] = close_pos_fri
    out["fri_was_friday"] = was_friday.astype(float)
    out["fri_above_sma"] = above_sma.astype(float)
    out["is_monday_open"] = is_monday_open.astype(float)
    out["ret_thr"] = ret_thr
    out["close_pos_thr"] = close_pos_thr
    out["hold_bars"] = hold_bars
    out["tp_atr"] = tp_atr
    return out


def generate_signals(df, ret_thr, close_pos_thr, ma_len, hold_bars, tp_atr):
    sma, ret_fri, close_pos_fri, was_friday, above_sma, is_monday_open = _weekday_features(df, ma_len)
    atr = _atr(df, _ATR_N)

    weak_friday = (ret_fri < -ret_thr) | (close_pos_fri < close_pos_thr)
    weak_friday = weak_friday.fillna(False)

    entries = (is_monday_open & was_friday & above_sma & weak_friday).fillna(False).astype(bool)

    trade_id = entries.cumsum()
    has_entry = trade_id > 0

    bars_since_entry = df.groupby(trade_id).cumcount()
    entry_price = df.groupby(trade_id)["open"].transform("first")
    entry_atr = atr.groupby(trade_id).transform("first")

    tp_level = entry_price + tp_atr * entry_atr

    exit_hold = has_entry & (bars_since_entry == hold_bars)
    exit_tp = (
        has_entry
        & (bars_since_entry >= 1)
        & (bars_since_entry <= hold_bars)
        & (df["close"] >= tp_level)
    )

    exits = (exit_hold | exit_tp).fillna(False).astype(bool)

    return entries, exits