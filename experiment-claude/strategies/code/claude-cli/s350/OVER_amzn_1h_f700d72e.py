import pandas as pd
import numpy as np

PARAM_SPACE = {
    "q": (0.10, 0.45, "float"),
    "min_ret_neg": (0.0005, 0.02, "float"),
    "friday_weight": (0.0, 1.0, "float"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, q, min_ret_neg, friday_weight, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    rng = (high - low)
    # umbral de cierre débil dentro del rango de la sesión (barra actual)
    weak_close_level = low + q * rng
    # retorno intrabarra actual (close vs open de la misma barra), sin mirar al futuro
    bar_return = (close - open_) / open_

    # marcador de día de la semana de la barra actual (0=lunes ... 4=viernes)
    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_friday = (dow == 4).astype(float)

    # score continuo: cuanto más débil el cierre y más negativo el retorno,
    # más alto el score; friday_weight pondera un extra en viernes
    weakness = (weak_close_level - close) / rng.replace(0, np.nan)
    weakness = weakness.fillna(0.0)
    score = weakness - bar_return + friday_weight * is_friday

    out = pd.DataFrame(index=df.index)
    out["rng"] = rng
    out["weak_close_level"] = weak_close_level
    out["bar_return"] = bar_return
    out["is_friday"] = is_friday
    out["weakness"] = weakness
    out["score"] = score
    return out


def generate_signals(df, q, min_ret_neg, friday_weight, hold_bars):
    ind = indicators(df, q, min_ret_neg, friday_weight, hold_bars)

    close = df["close"]
    high = df["high"]
    low = df["low"]
    rng = ind["rng"]
    bar_return = ind["bar_return"]

    valid_rng = rng > 0

    weak_close = close <= ind["weak_close_level"]
    negative_return = bar_return <= -min_ret_neg

    # viernes recibe un umbral de retorno más laxo (más fácil disparar),
    # ponderado por friday_weight: a mayor peso, menor exigencia de caída
    friday_threshold_relief = friday_weight * min_ret_neg * ind["is_friday"]
    negative_return_adj = bar_return <= (-min_ret_neg + friday_threshold_relief)

    entries = valid_rng & weak_close & negative_return_adj
    entries = entries.fillna(False)

    # salida: en la barra siguiente a la entrada, o tras hold_bars barras
    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        exit_pos = i + hold_bars
        if exit_pos < n:
            exits.iloc[exit_pos] = True
        else:
            exits.iloc[n - 1] = True

    return entries, exits