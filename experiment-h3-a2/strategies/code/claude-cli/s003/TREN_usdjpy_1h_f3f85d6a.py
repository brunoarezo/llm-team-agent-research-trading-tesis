import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Carry del yen (USD/JPY, 1h): compra en retrocesos superficiales del RSI
# dentro de una tendencia alcista intacta (close > SMA larga), con filtro de
# volatilidad realizada para evitar episodios de desapalancamiento del carry.
# Salida por sobrecompra del RSI, por pérdida de tendencia o por tiempo.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "sma_period": (100, 300, "int"),     # filtro de tendencia (referencia: 200)
    "rsi_period": (7, 21, "int"),        # periodo del RSI (referencia: 14)
    "rsi_entry": (30.0, 50.0, "float"),  # umbral de retroceso superficial (referencia: 40)
    "rsi_exit": (55.0, 75.0, "float"),   # umbral de sobrecompra para salir (referencia: 65)
    "vol_mult": (1.2, 3.0, "float"),     # múltiplo de la mediana de volatilidad (referencia: 2)
}

# Salida por tiempo: fija, no es un parámetro libre optimizable.
_EXIT_BARS = 40
_VOL_WINDOW = 50
_VOL_MEDIAN_WINDOW = 500


def _rsi(close, rsi_period):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / rsi_period, adjust=False, min_periods=rsi_period).mean()
    avg_loss = loss.ewm(alpha=1.0 / rsi_period, adjust=False, min_periods=rsi_period).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    # Warmup sin datos suficientes: valor neutro, no usa información futura.
    rsi = rsi.fillna(50.0)
    return rsi


def indicators(df, sma_period, rsi_period, rsi_entry, rsi_exit, vol_mult):
    close = df["close"]

    sma_trend = close.rolling(sma_period, min_periods=sma_period).mean()
    rsi = _rsi(close, rsi_period)

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(_VOL_WINDOW, min_periods=_VOL_WINDOW).std()
    vol_median = realized_vol.rolling(
        _VOL_MEDIAN_WINDOW, min_periods=_VOL_WINDOW
    ).median()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["trend_gap"] = close - sma_trend
    out["rsi"] = rsi
    out["rsi_entry_dist"] = rsi - rsi_entry
    out["rsi_exit_dist"] = rsi - rsi_exit
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["vol_headroom"] = (vol_mult * vol_median) - realized_vol
    return out


def generate_signals(df, sma_period, rsi_period, rsi_entry, rsi_exit, vol_mult):
    ind = indicators(df, sma_period, rsi_period, rsi_entry, rsi_exit, vol_mult)
    close = df["close"]

    trend_ok = close > ind["sma_trend"]
    rsi = ind["rsi"]
    cross_up = (rsi.shift(1) < rsi_entry) & (rsi >= rsi_entry)
    vol_ok = ind["realized_vol"] <= (vol_mult * ind["vol_median"])

    entries_raw = (trend_ok & cross_up & vol_ok).fillna(False).astype(bool)

    exit_condition = ((rsi > rsi_exit) | (~trend_ok)).fillna(False).astype(bool)

    entries_arr = entries_raw.to_numpy()
    exit_cond_arr = exit_condition.to_numpy()
    n = len(df)

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                bars_in_trade = 0
                entries_out[i] = True
        else:
            bars_in_trade += 1
            if exit_cond_arr[i] or bars_in_trade >= _EXIT_BARS:
                exits_out[i] = True
                in_position = False

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)
    return entries, exits