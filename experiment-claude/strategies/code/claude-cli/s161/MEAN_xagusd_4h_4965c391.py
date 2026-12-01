import numpy as np
import pandas as pd

PARAM_SPACE = {
    "caida_n": (5, 30, "int"),      # barras para el retorno acumulado y para la ventana de pico de volumen
    "z_caida": (1.0, 3.0, "float"), # umbral de caida en desviaciones tipicas
    "vol_n": (10, 60, "int"),       # ventana para estimar la volatilidad del retorno y para la media de salida
    "stop_atr": (1.0, 4.0, "float"),# multiplo de ATR para el stop de proteccion
    "hold_max": (5, 60, "int"),     # barras maximas en posicion
}


def indicators(df, caida_n, z_caida, vol_n, stop_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Retorno logarítmico barra a barra y su acumulado sobre caida_n barras
    log_ret = np.log(close / close.shift(1))
    cum_ret = log_ret.rolling(caida_n).sum()

    # Volatilidad del retorno de 1 barra estimada sobre vol_n barras, escalada a caida_n barras
    ret_std_1b = log_ret.rolling(vol_n).std()
    sigma_n = ret_std_1b * np.sqrt(caida_n)

    z_score = cum_ret / sigma_n

    # Agotamiento de tics: volumen de la barra previa y máximo de las últimas
    # caida_n barras terminando en la barra previa (nada usa la barra actual ni el futuro)
    vol_prev = volume.shift(1)
    vol_roll_max_prev = volume.rolling(caida_n).max().shift(1)
    vol_peak_passed = ((vol_prev >= vol_roll_max_prev) & (volume < vol_prev)).astype(float)

    # Media móvil de salida (recuperación de precio)
    exit_ma_window = max(1, vol_n // 2)
    exit_ma = close.rolling(exit_ma_window).mean()

    # ATR(14) causal
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["cum_ret"] = cum_ret
    out["sigma_n"] = sigma_n
    out["z_score"] = z_score
    out["volume"] = volume
    out["vol_prev"] = vol_prev
    out["vol_roll_max_prev"] = vol_roll_max_prev
    out["vol_peak_passed"] = vol_peak_passed
    out["exit_ma"] = exit_ma
    out["atr"] = atr
    return out


def generate_signals(df, caida_n, z_caida, vol_n, stop_atr, hold_max):
    ind = indicators(df, caida_n, z_caida, vol_n, stop_atr, hold_max)

    close_vals = df["close"].to_numpy(dtype=float)
    z_score = ind["z_score"].to_numpy(dtype=float)
    vol_peak_passed = ind["vol_peak_passed"].to_numpy(dtype=float) > 0.5
    exit_ma = ind["exit_ma"].to_numpy(dtype=float)
    atr = ind["atr"].to_numpy(dtype=float)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # Condición de entrada: caída extrema (z_score) confirmada por agotamiento
    # de tics (pico de volumen ya superado y actividad decayendo)
    valid_z = ~np.isnan(z_score)
    entry_cond = valid_z & (z_score < -z_caida) & vol_peak_passed

    in_position = False
    entry_price = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            exit_signal = False

            if not np.isnan(exit_ma[i]) and close_vals[i] > exit_ma[i]:
                exit_signal = True

            if bars_in_trade >= hold_max:
                exit_signal = True

            if not np.isnan(atr[i]) and close_vals[i] < (entry_price - stop_atr * atr[i]):
                exit_signal = True

            if exit_signal:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_trade = 0
        else:
            if entry_cond[i]:
                entries[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_in_trade = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits