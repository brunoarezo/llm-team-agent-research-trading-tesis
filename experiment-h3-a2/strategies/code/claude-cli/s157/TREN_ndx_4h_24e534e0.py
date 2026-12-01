import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "canal_n": (20, 80, "int"),        # longitud del canal de Donchian de entrada (ruptura)
    "salida_n": (10, 40, "int"),       # longitud del canal de Donchian de salida
    "vol_n": (10, 40, "int"),          # ventana de la volatilidad realizada (std de retornos log)
    "vol_regime_n": (100, 400, "int"), # ventana de la mediana móvil de volatilidad (filtro de régimen)
    "atr_stop": (2.0, 6.0, "float"),   # multiplicador de ATR para el trailing stop
}


def indicators(df, canal_n, salida_n, vol_n, vol_regime_n, atr_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Canal de Donchian para la entrada (ruptura al alza), excluyendo la barra en curso
    donchian_upper = high.rolling(canal_n, min_periods=canal_n).max().shift(1)

    # Canal de Donchian para la salida (ruptura a la baja), excluyendo la barra en curso
    donchian_lower_exit = low.rolling(salida_n, min_periods=salida_n).min().shift(1)

    # Volatilidad realizada: desviación típica de los retornos log sobre vol_n barras
    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_n, min_periods=vol_n).std()

    # Régimen de volatilidad: mediana móvil de la volatilidad realizada sobre vol_regime_n barras
    vol_median = realized_vol.rolling(vol_regime_n, min_periods=vol_regime_n).median()

    # ATR(14) clásico, para el trailing stop
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["donchian_upper"] = donchian_upper
    out["donchian_lower_exit"] = donchian_lower_exit
    out["realized_vol"] = realized_vol
    out["vol_median"] = vol_median
    out["atr"] = atr
    out["vol_regime_ok"] = (realized_vol <= vol_median).astype(float)
    return out


def generate_signals(df, canal_n, salida_n, vol_n, vol_regime_n, atr_stop):
    ind = indicators(df, canal_n, salida_n, vol_n, vol_regime_n, atr_stop)

    close = df["close"]
    high = df["high"]
    donchian_upper = ind["donchian_upper"]
    donchian_lower_exit = ind["donchian_lower_exit"]
    realized_vol = ind["realized_vol"]
    vol_median = ind["vol_median"]
    atr = ind["atr"]

    # Condición de ruptura: close cruza por encima del canal de Donchian de entrada
    breakout_now = close > donchian_upper
    breakout_prev = close.shift(1) <= donchian_upper.shift(1)
    cross_up = (breakout_now & breakout_prev).fillna(False)

    # Filtro de régimen: la volatilidad realizada no supera su propia mediana móvil
    regime_ok = (realized_vol <= vol_median).fillna(False)

    entry_raw = (cross_up & regime_ok).to_numpy()

    # Salida por canal: close cae por debajo del mínimo de las salida_n barras anteriores
    exit_channel = (close < donchian_lower_exit).fillna(False).to_numpy()

    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    atr_arr = atr.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    running_max = np.nan

    for i in range(n):
        if not in_position:
            if entry_raw[i]:
                entries[i] = True
                in_position = True
                running_max = high_arr[i]
        else:
            if high_arr[i] > running_max:
                running_max = high_arr[i]

            atr_i = atr_arr[i]
            atr_stop_hit = False
            if not math.isnan(atr_i):
                stop_level = running_max - atr_stop * atr_i
                if close_arr[i] < stop_level:
                    atr_stop_hit = True

            if exit_channel[i] or atr_stop_hit:
                exits[i] = True
                in_position = False
                running_max = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits