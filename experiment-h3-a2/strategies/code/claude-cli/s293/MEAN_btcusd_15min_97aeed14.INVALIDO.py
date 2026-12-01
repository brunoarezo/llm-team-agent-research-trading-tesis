import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_caida": (3, 20, "int"),
    "k_sigma": (1.0, 4.0, "float"),
    "mult_vol": (1.0, 4.0, "float"),
    "hold_max": (8, 200, "int"),
    "stop_sigma": (1.0, 4.0, "float"),
}

# Ventana de fin de semana fija (no es un parámetro libre a optimizar):
# viernes desde las 21:00 hasta el final del domingo (hora del índice del df).
_WKND_START_HOUR = 21


def _weekend_mask(df):
    dow = df.index.dayofweek  # lunes=0 ... domingo=6
    hour = df.index.hour
    is_friday_night = (dow == 4) & (hour >= _WKND_START_HOUR)
    is_saturday = dow == 5
    is_sunday = dow == 6
    return pd.Series(is_friday_night | is_saturday | is_sunday, index=df.index)


def indicators(df, n_caida, k_sigma, mult_vol, hold_max, stop_sigma):
    close = df["close"]
    volume = df["volume"]

    # Retorno acumulado de las ultimas n_caida barras (causal: usa solo pasado).
    cum_return = close.pct_change(n_caida)

    # Desviacion tipica de ese mismo retorno de n_caida barras, medida sobre
    # una ventana movil de hasta 1000 barras (causal, sin usar la serie completa).
    ret_std = cum_return.rolling(window=1000, min_periods=100).std()

    # Mediana de volumen de tics de las ultimas 96 barras (causal).
    vol_median = volume.rolling(window=96, min_periods=20).median()
    vol_ratio = volume / vol_median

    is_weekend = _weekend_mask(df).astype(float)

    # Precio de cierre previo al inicio de la caida (referencia para la reversion).
    pre_crash_close = close.shift(n_caida)

    # Desviacion tipica del retorno de 1 barra (para el stop).
    one_bar_ret = close.pct_change(1)
    ret_std_1bar = one_bar_ret.rolling(window=1000, min_periods=100).std()

    out = pd.DataFrame(
        {
            "cum_return": cum_return,
            "ret_std": ret_std,
            "drop_threshold": -k_sigma * ret_std,
            "vol_ratio": vol_ratio,
            "vol_threshold": pd.Series(mult_vol, index=df.index),
            "is_weekend": is_weekend,
            "pre_crash_close": pre_crash_close,
            "ret_std_1bar": ret_std_1bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_caida, k_sigma, mult_vol, hold_max, stop_sigma):
    close = df["close"]
    volume = df["volume"]

    is_weekend = _weekend_mask(df)

    cum_return = close.pct_change(n_caida)
    ret_std = cum_return.rolling(window=1000, min_periods=100).std()
    cond_drop = cum_return < (-k_sigma * ret_std)

    vol_median = volume.rolling(window=96, min_periods=20).median()
    cond_vol = volume > (mult_vol * vol_median)

    raw_signal = (is_weekend & cond_drop & cond_vol).fillna(False)

    # La entrada se ejecuta en la apertura de la barra siguiente a la senal.
    entries = raw_signal.shift(1).fillna(False)

    # --- Construccion causal de referencias necesarias para la salida ---
    # Precio de cierre inmediatamente anterior al inicio de la caida, alineado
    # a la barra de entrada (t+1): close[t - n_caida] == close.shift(n_caida+1)
    # evaluado en la barra de entrada.
    pre_crash_at_entry_raw = close.shift(n_caida + 1)
    pre_crash_ref = pre_crash_at_entry_raw.where(entries).ffill()

    # Precio de entrada, propagado hacia adelante desde la ultima entrada (causal).
    entry_price = close.where(entries).ffill()

    # Desviacion tipica de 1 barra, capturada en el momento de la entrada.
    one_bar_ret = close.pct_change(1)
    ret_std_1bar = one_bar_ret.rolling(window=1000, min_periods=100).std()
    entry_std = ret_std_1bar.where(entries).ffill()

    # Barras transcurridas desde la ultima entrada (causal: solo cuenta pasado).
    entry_group = entries.cumsum()
    bars_since_entry = entries.groupby(entry_group).cumcount().astype(float)
    # Antes de la primera entrada no hay posicion; se marca con un valor grande.
    bars_since_entry = bars_since_entry.where(entry_group > 0, np.inf)

    stop_level = entry_price - stop_sigma * entry_std * entry_price

    cond_revert = close > pre_crash_ref
    cond_hold_max = bars_since_entry >= hold_max
    cond_stop = close < stop_level

    exits = (cond_revert | cond_hold_max | cond_stop).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits