import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 6, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "pct_vol": (0.70, 0.97, "float"),
    "hold_max": (3, 30, "int"),
    "atr_period": (7, 21, "int"),
}


def indicators(df, n_down, k_atr, pct_vol, hold_max, atr_period):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # True Range y ATR (usando solo datos hasta la barra actual)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    # Barra bajista
    is_down = (close < open_).astype(int)

    # Cuenta de barras bajistas consecutivas terminando en la barra actual
    down_streak = is_down.groupby((is_down != is_down.shift(1)).cumsum()).cumcount() + 1
    down_streak = down_streak.where(is_down == 1, 0)

    # Retorno acumulado de las últimas n_down barras (close actual vs close n_down barras atrás)
    cum_return = close / close.shift(n_down) - 1.0

    # ATR de referencia: el de la barra anterior al inicio de la secuencia de n_down barras
    atr_ref = atr.shift(n_down)

    # Umbral de caída en términos de ATR relativo al precio de referencia
    down_threshold = -k_atr * (atr_ref / close.shift(n_down))

    # Percentil móvil del volumen de las últimas 200 barras (excluyendo la barra actual del cálculo
    # de referencia no es estrictamente necesario, pero usamos ventana que incluye la barra actual
    # solo para el propio ranking, sin mirar al futuro)
    vol_window = 200
    vol_percentile_rank = volume.rolling(window=vol_window, min_periods=vol_window).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )

    # Máximo de las últimas n_down barras (para la salida por reversión completada)
    high_of_streak = high.rolling(window=n_down, min_periods=n_down).max()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["down_streak"] = down_streak
    out["cum_return"] = cum_return
    out["down_threshold"] = down_threshold
    out["vol_percentile_rank"] = vol_percentile_rank
    out["pct_vol_param"] = pct_vol
    out["high_of_streak"] = high_of_streak
    return out


def generate_signals(df, n_down, k_atr, pct_vol, hold_max, atr_period):
    ind = indicators(df, n_down, k_atr, pct_vol, hold_max, atr_period)

    close = df["close"]

    cond_streak = ind["down_streak"] >= n_down
    cond_drop = ind["cum_return"] < ind["down_threshold"]
    cond_vol = ind["vol_percentile_rank"] >= pct_vol

    setup = cond_streak & cond_drop & cond_vol
    setup = setup.fillna(False)

    # Entrada: en la barra siguiente a la confirmación (barra ya cerrada) -> shift(1)
    entries = setup.shift(1).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    target_level = np.nan

    for i in range(n):
        if not in_position:
            if entries.iloc[i]:
                in_position = True
                entry_idx = i
                # nivel objetivo: máximo de la secuencia de n_down barras que
                # confirmó la señal, calculado en la barra anterior (i-1)
                if i - 1 >= 0:
                    target_level = ind["high_of_streak"].iloc[i - 1]
                else:
                    target_level = np.nan
        else:
            bars_held = i - entry_idx
            reverted = (not np.isnan(target_level)) and (close.iloc[i] > target_level)
            timed_out = bars_held >= hold_max
            if reverted or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                target_level = np.nan

    return entries, exits