import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "n_push": (5, 40, "int"),
    "lookback_dist": (50, 400, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_ma, k_sigma, n_push, lookback_dist, hold_max):
    close = df["close"]

    # Media móvil y volatilidad de retornos (causales, solo datos pasados)
    ma = close.rolling(n_ma).mean()
    returns = close.pct_change()
    std_ret = returns.rolling(n_ma).std()

    # Distancia del cierre a la media, normalizada en unidades de sigma
    # de retorno (medida continua, no un corte de régimen)
    dist_rel = (close - ma) / ma
    z = dist_rel / std_ret.replace(0.0, np.nan)

    # Bandas de precio equivalentes a k_sigma, solo para inspección/diagnóstico
    band_lower = ma * (1.0 - k_sigma * std_ret)
    band_upper = ma * (1.0 + k_sigma * std_ret)

    # Retorno acumulado del impulso de n_push barras y su decil histórico
    # (rolling.quantile es trailing: usa únicamente la ventana pasada)
    cum_ret = close.pct_change(n_push)
    decile_low = cum_ret.rolling(lookback_dist).quantile(0.1)
    decile_high = cum_ret.rolling(lookback_dist).quantile(0.9)

    out = pd.DataFrame(
        {
            "ma": ma,
            "std_ret": std_ret,
            "z": z,
            "band_lower": band_lower,
            "band_upper": band_upper,
            "cum_ret": cum_ret,
            "decile_low": decile_low,
            "decile_high": decile_high,
            "hold_max_bars": pd.Series(hold_max, index=df.index),
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_ma, k_sigma, n_push, lookback_dist, hold_max):
    close = df["close"]
    ind = indicators(df, n_ma, k_sigma, n_push, lookback_dist, hold_max)

    z = ind["z"]
    ma = ind["ma"]
    cum_ret = ind["cum_ret"]
    decile_low = ind["decile_low"]

    # Señal cruda de sobreextensión BAJISTA (equivalente simétrico del
    # corte alcista descrito en la tesis): cierre muy por debajo de su
    # media en sigmas de retorno, con impulso reciente negativo y en el
    # decil inferior de su propia distribución de lookback.
    raw_signal = (z < -k_sigma) & (cum_ret < 0) & (cum_ret <= decile_low)
    raw_signal = raw_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    ma_vals = ma.to_numpy()
    raw_vals = raw_signal.to_numpy()

    in_position = False
    entry_bar = -1

    for i in range(n):
        if not in_position:
            if raw_vals[i]:
                entries.iat[i] = True
                in_position = True
                entry_bar = i
        else:
            bars_held = i - entry_bar
            recovered_ma = (
                not np.isnan(close_vals[i])
                and not np.isnan(ma_vals[i])
                and close_vals[i] >= ma_vals[i]
            )
            if recovered_ma or bars_held >= hold_max:
                exits.iat[i] = True
                in_position = False

    return entries, exits