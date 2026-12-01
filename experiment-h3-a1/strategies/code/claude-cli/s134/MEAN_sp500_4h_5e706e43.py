import numpy as np
import pandas as pd

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),          # periodo del ATR (rango medio) usado como referencia de volatilidad
    "exp_mult": (1.2, 3.0, "float"),  # cuanto debe superar el rango de la barra al ATR para considerarla "expansion"
    "close_pos": (0.15, 0.5, "float"),# posicion relativa maxima del cierre dentro del rango (cuartil inferior)
    "ma_len": (50, 250, "int"),       # longitud de la SMA que define el regimen alcista de fondo
    "stop_atr": (0.5, 3.0, "float"),  # distancia del stop por debajo del minimo de la barra señal, en ATR
}

# Numero de barras maximo que se mantiene la operacion si no se activa ni el
# objetivo ni el stop (salida por tiempo). No es un parametro libre: es una
# salvaguarda temporal fija, no un eje central de la tesis.
HOLD_BARS = 12


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, atr_n, exp_mult, close_pos, ma_len, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    atr = _atr(df, atr_n)
    rng = high - low
    rng_safe = rng.replace(0.0, np.nan)
    close_pos_val = (close - low) / rng_safe

    ma = close.rolling(ma_len, min_periods=ma_len).mean()
    range_ratio = rng / atr.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["range"] = rng
    out["range_ratio"] = range_ratio
    out["close_pos_val"] = close_pos_val
    out["ma"] = ma
    out["bearish_bar"] = (close < open_).astype(float)
    out["trend_ok"] = (close > ma).astype(float)
    out["stop_level_ref"] = low - stop_atr * atr
    return out


def generate_signals(df, atr_n, exp_mult, close_pos, ma_len, stop_atr):
    n = len(df)
    idx = df.index

    high = df["high"].to_numpy(dtype=float)
    low = df["low"].to_numpy(dtype=float)
    close = df["close"].to_numpy(dtype=float)
    open_ = df["open"].to_numpy(dtype=float)

    atr = _atr(df, atr_n).to_numpy(dtype=float)
    rng = high - low
    with np.errstate(divide="ignore", invalid="ignore"):
        close_pos_val = np.where(rng > 0, (close - low) / rng, np.nan)
        range_ratio = np.where(atr > 0, rng / atr, np.nan)

    ma = df["close"].rolling(ma_len, min_periods=ma_len).mean().to_numpy(dtype=float)

    bearish_bar = close < open_
    trend_ok = close > ma

    valid = ~np.isnan(range_ratio) & ~np.isnan(close_pos_val) & ~np.isnan(ma) & ~np.isnan(atr)

    signal = np.zeros(n, dtype=bool)
    signal[valid] = (
        (range_ratio[valid] > exp_mult)
        & (close_pos_val[valid] < close_pos)
        & bearish_bar[valid]
        & trend_ok[valid]
    )

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    sig_high = 0.0
    stop_level = 0.0
    bars_held = 0

    for i in range(1, n):
        if not in_position:
            # la barra i-1 ya cerro y cumplio la condicion de señal;
            # se entra a la apertura de la barra siguiente (i).
            if signal[i - 1] and not np.isnan(atr[i - 1]):
                in_position = True
                entries[i] = True
                sig_high = high[i - 1]
                stop_level = low[i - 1] - stop_atr * atr[i - 1]
                bars_held = 0
        else:
            bars_held += 1
            exit_now = False
            if close[i] > sig_high:
                exit_now = True
            elif close[i] < stop_level:
                exit_now = True
            elif bars_held >= HOLD_BARS:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=idx, dtype=bool)
    exits = pd.Series(exits, index=idx, dtype=bool)

    return entries, exits