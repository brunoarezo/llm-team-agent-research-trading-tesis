import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (60, 200, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "vol_mult": (1.0, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
    "take_sigma": (1.0, 4.0, "float"),
}


def indicators(df, n_vol, k_sigma, vol_mult, hold_bars, take_sigma):
    close = df["close"]
    volume = df["volume"]

    # Retorno de la barra recién cerrada (no usa información futura).
    ret = close / close.shift(1) - 1

    # Volatilidad reciente del propio par, calculada SOLO con barras previas
    # ya cerradas (se desplaza un paso para no incluir el propio choque en
    # el umbral que lo mide).
    std_movil = ret.rolling(n_vol, min_periods=n_vol).std().shift(1)

    # Volumen de tics medio reciente, también solo con barras previas.
    vol_ma = volume.rolling(n_vol, min_periods=n_vol).mean().shift(1)

    vol_ratio = volume / vol_ma
    entry_threshold = -k_sigma * std_movil
    take_threshold = take_sigma * std_movil

    out = pd.DataFrame(
        {
            "ret": ret,
            "std_movil": std_movil,
            "vol_ma": vol_ma,
            "vol_ratio": vol_ratio,
            "entry_threshold": entry_threshold,
            "take_threshold": take_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_vol, k_sigma, vol_mult, hold_bars, take_sigma):
    ind = indicators(df, n_vol, k_sigma, vol_mult, hold_bars, take_sigma)

    ret = ind["ret"]
    std_movil = ind["std_movil"]
    vol_ma = ind["vol_ma"]
    volume = df["volume"]

    # Choque bajista en la barra recién cerrada, medido contra la
    # volatilidad reciente del propio par, y confirmado por un pico de
    # actividad (volumen de tics) frente a su media móvil reciente.
    valid = std_movil.notna() & vol_ma.notna()
    entry_signal = valid & (ret <= -k_sigma * std_movil) & (volume > vol_mult * vol_ma)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close = df["close"].to_numpy()
    entry_sig_vals = entry_signal.to_numpy()
    std_vals = std_movil.to_numpy()

    in_position = False
    entry_price = np.nan
    entry_idx = -1

    for i in range(n):
        if not in_position:
            if entry_sig_vals[i]:
                entries.iat[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_idx = i
        else:
            bars_held = i - entry_idx
            cum_ret = close_vals[i] / entry_price - 1
            std_now = std_vals[i]

            take_profit_hit = (not np.isnan(std_now)) and (cum_ret > take_sigma * std_now)
            hold_expired = bars_held >= hold_bars

            if take_profit_hit or hold_expired:
                exits.iat[i] = True
                in_position = False
                entry_price = np.nan
                entry_idx = -1

    return entries, exits