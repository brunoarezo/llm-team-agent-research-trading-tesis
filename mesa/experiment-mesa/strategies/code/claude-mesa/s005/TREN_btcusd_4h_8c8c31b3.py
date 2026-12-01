import pandas as pd
import numpy as np

PARAM_SPACE = {
    "imp_atr": (3.0, 6.0, "float"),
    "trail_atr": (3.5, 5.5, "float"),
    "hold_max": (8, 20, "int"),
}

_ATR_LEN = 20
_TREND_LEN = 100
_K_SET = (3, 5, 8, 12)


def _atr(df, length):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


def _util_mask(df):
    # Barras cuya hora de broker es distinta de 00:00
    return df.index.hour != 0


def indicators(df, imp_atr, trail_atr, hold_max):
    close = df["close"]
    atr = _atr(df, _ATR_LEN)
    sma_trend = close.rolling(_TREND_LEN, min_periods=_TREND_LEN).mean()
    util = pd.Series(_util_mask(df), index=df.index)

    n = len(df)
    pos = np.arange(n)
    close_vals = close.values
    atr_vals = atr.values
    util_vals = util.values

    # Mapeo de cada posicion i a la posicion de la k-esima barra util anterior
    # (indices sobre la subserie util, pero expresados en posiciones del df completo)
    util_positions = pos[util_vals]
    util_index_of_pos = np.full(n, -1, dtype=np.int64)
    util_index_of_pos[util_vals] = np.arange(len(util_positions))

    max_imp = np.full(n, np.nan)

    util_pos_list = util_positions
    n_util = len(util_pos_list)
    if n_util > 0:
        close_util = close_vals[util_pos_list]
        atr_util = atr_vals[util_pos_list]
        for k in _K_SET:
            if n_util <= k:
                continue
            diff = np.full(n_util, np.nan)
            diff[k:] = close_util[k:] - close_util[:-k]
            atr_prev_k = np.full(n_util, np.nan)
            atr_prev_k[k:] = atr_util[:-k]
            imp_k = np.where(atr_prev_k > 0, diff / atr_prev_k, np.nan)
            # Colocar en posiciones del df completo
            full_imp_k = np.full(n, np.nan)
            full_imp_k[util_pos_list] = imp_k
            max_imp = np.fmax(max_imp, full_imp_k)

    max_impulse_atr = pd.Series(max_imp, index=df.index)

    out = pd.DataFrame({
        "atr": atr,
        "sma_trend": sma_trend,
        "max_impulse_atr": max_impulse_atr,
        "is_util": util,
    }, index=df.index)
    return out


def generate_signals(df, imp_atr, trail_atr, hold_max):
    close = df["close"]
    ind = indicators(df, imp_atr, trail_atr, hold_max)
    atr = ind["atr"]
    sma_trend = ind["sma_trend"]
    max_impulse_atr = ind["max_impulse_atr"]
    util = ind["is_util"].values

    n = len(df)
    close_vals = close.values
    atr_vals = atr.values
    sma_vals = sma_trend.values
    imp_vals = max_impulse_atr.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    A = np.nan
    M = np.nan
    hold_count = 0

    for i in range(n):
        if not util[i]:
            # Barra no util: no se evalua nada, no actualiza M, no cuenta para hold_max
            continue

        if in_position:
            # Actualizar M ANTES de evaluar salida (no puede cerrar en su propia barra de entrada
            # porque esta barra ya es posterior a la entrada, dado el continue de arriba cuando no-util,
            # y porque la entrada marca hold_count=0 y salta evaluacion en la misma iteracion)
            M = max(M, close_vals[i])
            hold_count += 1

            trail_level = M - trail_atr * A
            should_exit = (close_vals[i] <= trail_level) or (hold_count >= hold_max)

            if should_exit:
                exits[i] = True
                in_position = False
                A = np.nan
                M = np.nan
                hold_count = 0
            continue

        # No en posicion: evaluar entrada
        if np.isnan(sma_vals[i]) or np.isnan(imp_vals[i]) or np.isnan(atr_vals[i]):
            continue

        cond_impulse = imp_vals[i] >= imp_atr
        cond_trend = close_vals[i] > sma_vals[i]

        if cond_impulse and cond_trend:
            entries[i] = True
            in_position = True
            A = atr_vals[i]
            M = close_vals[i]
            hold_count = 0

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)