import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),
    "n_est": (10, 40, "int"),
    "retro_atr": (0.3, 2.5, "float"),
    "obj_atr": (1.0, 5.0, "float"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _bars_since_max(x):
    # posiciones desde el final de la ventana hasta donde ocurrió el máximo
    # (0 = el máximo es la barra actual, len(x)-1 = el máximo es la más antigua)
    return len(x) - 1 - np.argmax(x)


def indicators(df, n_ma, n_est, retro_atr, obj_atr, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media móvil de tendencia y su valor de referencia n_ma/2 barras atrás
    despl = max(1, n_ma // 2)
    ma = close.rolling(n_ma).mean()
    ma_ref = ma.shift(despl)

    # ATR de 14 barras (solo con datos hasta la barra actual)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14).mean()

    # Máximo de las últimas n_est barras, usado para medir el retroceso
    roll_max = high.rolling(n_est).max()
    retroceso_atr = (roll_max - close) / atr

    # Estructura de máximos: se busca el máximo en una ventana más amplia
    # (2*n_est) y se exige que ese máximo haya ocurrido en la mitad más
    # reciente de esa ventana (últimas n_est barras). Si el máximo relevante
    # quedó en la mitad antigua, la estructura alcista ya se rompió.
    ventana_larga = 2 * n_est
    bars_since_high_largo = high.rolling(ventana_larga).apply(
        _bars_since_max, raw=True
    )

    out = pd.DataFrame(
        {
            "ma": ma,
            "ma_ref": ma_ref,
            "atr": atr,
            "roll_max": roll_max,
            "retroceso_atr": retroceso_atr,
            "bars_since_high_largo": bars_since_high_largo,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_ma, n_est, retro_atr, obj_atr, stop_atr):
    ind = indicators(df, n_ma, n_est, retro_atr, obj_atr, stop_atr)
    close = df["close"]

    cond_tendencia = (close > ind["ma"]) & (ind["ma"] > ind["ma_ref"])
    cond_retroceso = ind["retroceso_atr"] >= retro_atr
    cond_estructura = ind["bars_since_high_largo"] <= n_est

    entry_signal = (cond_tendencia & cond_retroceso & cond_estructura).fillna(False)

    hold_max = int(n_est * 3)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy()
    atr_vals = ind["atr"].to_numpy()
    signal_vals = entry_signal.to_numpy()
    n = len(df)

    in_position = False
    entry_price = 0.0
    entry_atr = 0.0
    entry_idx = 0

    for i in range(n):
        if not in_position:
            if signal_vals[i] and not np.isnan(atr_vals[i]) and atr_vals[i] > 0:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                entry_idx = i
        else:
            price = close_vals[i]
            bars_held = i - entry_idx
            hit_target = price >= entry_price + obj_atr * entry_atr
            hit_stop = price <= entry_price - stop_atr * entry_atr
            hit_time = bars_held >= hold_max
            if hit_target or hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False

    return entries, exits