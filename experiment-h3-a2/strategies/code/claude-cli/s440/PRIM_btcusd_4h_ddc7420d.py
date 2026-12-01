import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "sigma_len": (15, 100, "int"),
    "drop_bars": (2, 8, "int"),
    "drop_sigma": (1.5, 4.5, "float"),
    "vol_mult": (1.1, 2.5, "float"),
    "calm_ratio": (0.6, 1.1, "float"),
}


def indicators(df, sigma_len, drop_bars, drop_sigma, vol_mult, calm_ratio):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    log_ret = np.log(close / close.shift(1))

    # Volatilidad previa a la caida: calculada hasta t - drop_bars (shift adicional)
    sigma_raw = log_ret.rolling(window=sigma_len, min_periods=sigma_len).std()
    sigma = sigma_raw.shift(drop_bars)

    # Caida normalizada en unidades de la volatilidad previa
    drop_ret = close / close.shift(drop_bars) - 1.0
    d = drop_ret / sigma

    # Confirmacion de volumen: media de las ultimas 2 barras vs mediana de 200
    vol_recent2 = volume.rolling(window=2, min_periods=2).mean()
    vol_median200 = volume.rolling(window=200, min_periods=50).median()
    vol_ratio = vol_recent2 / vol_median200

    # Absorcion: close > close anterior y close en mitad superior del rango de la barra
    rng = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / rng

    # Volatilidad corta reciente (para la salida por calma)
    sigma_short = log_ret.rolling(window=max(2, sigma_len // 2), min_periods=max(2, sigma_len // 2)).std()

    # Referencias de nivel usadas en entrada/salida (no futuras: cada valor en t
    # usa solo barras <= t)
    ref_high_close = close.rolling(window=drop_bars, min_periods=drop_bars).max()
    ref_low_low = low.rolling(window=drop_bars, min_periods=drop_bars).min()

    out = pd.DataFrame(index=df.index)
    out["sigma_prev"] = sigma
    out["drop_norm"] = d
    out["vol_ratio"] = vol_ratio
    out["close_pos_in_range"] = close_pos_in_range
    out["sigma_short"] = sigma_short
    out["ref_high_close"] = ref_high_close
    out["ref_low_low"] = ref_low_low
    return out


def generate_signals(df, sigma_len, drop_bars, drop_sigma, vol_mult, calm_ratio):
    close = df["close"]
    ind = indicators(df, sigma_len, drop_bars, drop_sigma, vol_mult, calm_ratio)

    d = ind["drop_norm"]
    vol_ratio = ind["vol_ratio"]
    close_pos = ind["close_pos_in_range"]
    sigma_short = ind["sigma_short"]
    sigma_prev = ind["sigma_prev"]
    ref_high_close = ind["ref_high_close"]
    ref_low_low = ind["ref_low_low"]

    cond_drop = d <= -drop_sigma
    cond_vol = vol_ratio >= vol_mult
    cond_absorption = (close > close.shift(1)) & (close_pos >= 0.5)

    raw_entry = cond_drop & cond_vol & cond_absorption
    raw_entry = raw_entry.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    base_level = np.nan      # ref_high_close en la barra de senal (t), usado como umbral de recuperacion
    stop_level = np.nan      # ref_low_low en la barra de senal
    sigma_ref = np.nan       # sigma previa de referencia para la calma
    max_bars = 30            # tope de seguridad fijo amplio (no es parametro libre de la tesis)

    close_arr = close.values
    sigma_short_arr = sigma_short.values
    raw_entry_arr = raw_entry.values
    ref_high_arr = ref_high_close.values
    ref_low_arr = ref_low_low.values
    sigma_prev_arr = sigma_prev.values

    for t in range(n - 1):
        if not in_position:
            if raw_entry_arr[t]:
                # entrar en la apertura de t+1
                entries.iloc[t + 1] = True
                in_position = True
                entry_idx = t + 1
                base_level = ref_high_arr[t]
                stop_level = ref_low_arr[t]
                sigma_ref = sigma_prev_arr[t]
        else:
            bar = t + 1
            if bar <= entry_idx:
                continue
            c = close_arr[bar]
            bars_held = bar - entry_idx

            exit_now = False
            # (a) base cerrada: recupera el maximo de cierres previo a la cascada
            if not np.isnan(base_level) and c >= base_level:
                exit_now = True
            # (b) calma: volatilidad corta vuelve por debajo de calm_ratio * sigma de referencia
            if not exit_now and not np.isnan(sigma_ref):
                ss = sigma_short_arr[bar]
                if not np.isnan(ss) and ss <= calm_ratio * sigma_ref:
                    exit_now = True
            # (c) stop de estado: repreciacion, no liquidacion reabsorbible
            if not exit_now and not np.isnan(stop_level) and c < stop_level:
                exit_now = True
            # tope de seguridad amplio
            if not exit_now and bars_held >= max_bars:
                exit_now = True

            if exit_now:
                exits.iloc[bar] = True
                in_position = False
                entry_idx = -1
                base_level = np.nan
                stop_level = np.nan
                sigma_ref = np.nan

    # cierre forzado al final de la historia si queda posicion abierta
    if in_position and entry_idx != -1:
        exits.iloc[-1] = True

    return entries, exits