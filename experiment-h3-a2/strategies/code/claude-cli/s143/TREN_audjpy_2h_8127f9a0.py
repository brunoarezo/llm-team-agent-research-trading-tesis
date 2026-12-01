import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_corto": (5, 30, "int"),
    "ma_medio": (20, 80, "int"),
    "ma_largo": (60, 220, "int"),
    "n_vol": (10, 60, "int"),
    "stop_atr": (1.5, 5.0, "float"),
}

_N_ATR = 14
_PULL_N = 5
_VOL_STOP = 1.8


def indicators(df, ma_corto, ma_medio, ma_largo, n_vol, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_corto = close.rolling(ma_corto).mean()
    sma_medio = close.rolling(ma_medio).mean()
    sma_largo = close.rolling(ma_largo).mean()

    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(n_vol).std()
    vol_median = vol.rolling(500, min_periods=n_vol).median()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(_N_ATR).mean()

    tendencia_carry = sma_medio > sma_largo
    calma = vol < vol_median
    debajo_corto = close < sma_corto
    fue_debajo_reciente = debajo_corto.shift(1).rolling(_PULL_N).max().fillna(0).astype(bool)
    retroceso_confirmado = fue_debajo_reciente & (close > sma_corto)

    out = pd.DataFrame(index=df.index)
    out["sma_corto"] = sma_corto
    out["sma_medio"] = sma_medio
    out["sma_largo"] = sma_largo
    out["log_ret"] = log_ret
    out["vol"] = vol
    out["vol_median"] = vol_median
    out["atr"] = atr
    out["tendencia_carry"] = tendencia_carry
    out["calma"] = calma
    out["retroceso_confirmado"] = retroceso_confirmado
    out["vol_stop_umbral"] = vol_median * stop_atr * 0.0 + vol_median * _VOL_STOP
    return out


def generate_signals(df, ma_corto, ma_medio, ma_largo, n_vol, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_corto = close.rolling(ma_corto).mean()
    sma_medio = close.rolling(ma_medio).mean()
    sma_largo = close.rolling(ma_largo).mean()

    log_ret = np.log(close / close.shift(1))
    vol = log_ret.rolling(n_vol).std()
    vol_median = vol.rolling(500, min_periods=n_vol).median()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(_N_ATR).mean()

    tendencia_carry = sma_medio > sma_largo
    calma = vol < vol_median

    debajo_corto = close < sma_corto
    fue_debajo_reciente = debajo_corto.shift(1).rolling(_PULL_N).max().fillna(0).astype(bool)
    retroceso_confirmado = fue_debajo_reciente & (close > sma_corto)

    entries = (tendencia_carry & calma & retroceso_confirmado).fillna(False)

    tendencia_rota = sma_medio < sma_largo
    desapalancamiento = vol > (vol_median * _VOL_STOP)

    valid = entries.copy()
    entry_price = close.where(valid).ffill()
    stop_level = entry_price - stop_atr * atr.where(valid).ffill()
    stop_hit = close < stop_level

    exits = (tendencia_rota | desapalancamiento | stop_hit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits