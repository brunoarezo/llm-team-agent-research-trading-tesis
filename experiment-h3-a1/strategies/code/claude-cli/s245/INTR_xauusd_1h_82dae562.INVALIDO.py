import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "h_ini": (0, 12, "int"),
    "n_block": (3, 10, "int"),
    "umbral_ret": (0.3, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
    "lookback_days": (10, 40, "int"),
}

_ATR_PERIOD = 14  # fijo, no es parametro libre


def _atr_daily_causal(df):
    """ATR(14) diario, mapeado a las barras horarias usando solo dias
    completos ya cerrados (shift(1) antes de reindexar)."""
    daily = df.resample("1D").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna(subset=["close"])

    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_d = tr.rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()

    # el ATR de un dia solo se conoce completo cuando el dia termina:
    # para operar durante el dia D usamos el ATR calculado hasta D-1.
    atr_d_shifted = atr_d.shift(1)

    day_key = df.index.normalize()
    atr_hourly = atr_d_shifted.reindex(day_key)
    atr_hourly.index = df.index
    atr_hourly = atr_hourly.ffill()
    return atr_hourly


def indicators(df, h_ini, n_block, umbral_ret, hold_bars, lookback_days):
    close = df["close"]
    volume = df["volume"]

    hour = df.index.hour.to_numpy()
    offset = (hour - int(h_ini)) % 24
    is_block_end = pd.Series(offset == (int(n_block) - 1), index=df.index)

    # cambio de precio acumulado durante el bloque de n_block barras que
    # terminan en la barra actual (valido en cualquier barra, solo se usa
    # cuando is_block_end es True)
    price_change_block = close - close.shift(int(n_block))

    # participacion (tics/volumen) acumulada del mismo bloque
    tics_block = volume.rolling(int(n_block), min_periods=int(n_block)).sum()

    # serie compacta: un valor de tics_block por cada cierre de bloque
    # (una vez al dia), sobre la que se calcula la mediana historica
    tics_at_end = tics_block[is_block_end]
    median_at_end = (
        tics_at_end.shift(1)
        .rolling(int(lookback_days), min_periods=int(lookback_days))
        .median()
    )
    tics_median = median_at_end.reindex(df.index).ffill()

    atr_daily = _atr_daily_causal(df)

    out = pd.DataFrame(index=df.index)
    out["hour_offset"] = offset
    out["is_block_end"] = is_block_end.astype(float)
    out["atr_daily"] = atr_daily
    out["price_change_block"] = price_change_block
    out["tics_block"] = tics_block
    out["tics_median"] = tics_median
    out["entry_threshold_price"] = -float(umbral_ret) * atr_daily
    out["exit_target_offset"] = float(umbral_ret) * atr_daily
    return out


def generate_signals(df, h_ini, n_block, umbral_ret, hold_bars, lookback_days):
    ind = indicators(df, h_ini, n_block, umbral_ret, hold_bars, lookback_days)

    is_block_end = ind["is_block_end"] > 0.5
    caida_sin_participacion = (
        ind["price_change_block"] < ind["entry_threshold_price"]
    ) & (ind["tics_block"] < ind["tics_median"])

    entry_condition = (is_block_end & caida_sin_participacion).fillna(False).to_numpy()
    close = df["close"].to_numpy()
    atr_arr = ind["atr_daily"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    bars_in_trade = 0
    hold_n = int(hold_bars)

    for i in range(n):
        if not in_position:
            if entry_condition[i]:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr_arr[i] if not np.isnan(atr_arr[i]) else 0.0
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            target = entry_price + float(umbral_ret) * entry_atr
            if close[i] > target or bars_in_trade >= hold_n:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits