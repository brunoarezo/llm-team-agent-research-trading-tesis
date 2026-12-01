import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (1.0, 3.5, "float"),
    "ratio_tics": (0.5, 1.5, "float"),
    "vent_vol": (10, 80, "int"),
    "vent_tend": (30, 200, "int"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, umbral_ret, ratio_tics, vent_vol, vent_tend, hold_bars):
    close = df["close"]
    volume = df["volume"]

    ret = close.pct_change()

    # Desviacion tipica de retornos de las vent_vol barras PREVIAS (shift(1)
    # evita que la propia barra de desplazamiento infle su propio umbral).
    std_ret = ret.rolling(vent_vol).std().shift(1)

    # Media de volumen de tics de las vent_vol barras PREVIAS.
    vol_mean = volume.rolling(vent_vol).mean().shift(1)

    # Media movil de tendencia sobre la barra actual (no futura).
    sma_tend = close.rolling(vent_tend).mean()

    displacement_z = ret / std_ret
    activity_ratio = volume / vol_mean
    trend_signal = close - sma_tend

    return pd.DataFrame(
        {
            "ret": ret,
            "std_ret": std_ret,
            "vol_mean": vol_mean,
            "sma_tend": sma_tend,
            "displacement_z": displacement_z,
            "activity_ratio": activity_ratio,
            "trend_signal": trend_signal,
        },
        index=df.index,
    )


def generate_signals(df, umbral_ret, ratio_tics, vent_vol, vent_tend, hold_bars):
    ind = indicators(df, umbral_ret, ratio_tics, vent_vol, vent_tend, hold_bars)

    n = len(df)
    close = df["close"].to_numpy()
    open_ = df["open"].to_numpy()

    ret = ind["ret"].to_numpy()
    std_ret = ind["std_ret"].to_numpy()
    activity_ratio = ind["activity_ratio"].to_numpy()
    trend_signal = ind["trend_signal"].to_numpy()

    with np.errstate(invalid="ignore", divide="ignore"):
        dislocation = (
            (ret < -umbral_ret * std_ret)
            & (activity_ratio < ratio_tics)
            & (trend_signal > 0)
        )
    dislocation = np.where(np.isfinite(std_ret) & np.isfinite(activity_ratio) & np.isfinite(trend_signal), dislocation, False)
    dislocation = dislocation.astype(bool)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    prev_close_at_dislocation = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            # La barra i-1 fue la de desplazamiento -> se entra en la apertura de la barra i.
            if i >= 2 and dislocation[i - 1]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = open_[i]
                prev_close_at_dislocation = close[i - 2]
                bars_held = 0
            continue

        bars_held += 1
        exit_now = False

        # (a) el hueco de profundidad se rellena: el cierre recupera el cierre
        # previo a la barra de dislocacion.
        if np.isfinite(prev_close_at_dislocation) and close[i] >= prev_close_at_dislocation:
            exit_now = True

        # (b) tiempo maximo de mantenimiento.
        if bars_held >= hold_bars:
            exit_now = True

        # (c) la dislocacion era informacion: corte adicional por debajo del
        # precio de entrada, en multiplos de la volatilidad vigente al entrar.
        std_at_entry = std_ret[entry_idx] if entry_idx >= 0 else np.nan
        if np.isfinite(std_at_entry) and close[i] <= entry_price * (1.0 - umbral_ret * std_at_entry):
            exit_now = True

        if exit_now:
            exits[i] = True
            in_position = False
            entry_idx = -1
            entry_price = np.nan
            prev_close_at_dislocation = np.nan
            bars_held = 0

    return pd.Series(entries, index=df.index), pd.Series(exits, index=df.index)