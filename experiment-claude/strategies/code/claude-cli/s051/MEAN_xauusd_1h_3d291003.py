import numpy as np
import pandas as pd

PARAM_SPACE = {
    "b": (0.5, 3.0, "float"),
    "v_mult": (1.2, 4.0, "float"),
    "T": (200, 800, "int"),
    "max_bars": (10, 50, "int"),
    "stop_atr": (0.8, 3.0, "float"),
}

_SIGMA_WINDOW = 200
_VOL_WINDOW = 200
_ATR_WINDOW = 20
_CONFIRM_LOOKAHEAD = 2  # confirmar agotamiento en la barra siguiente o la subsiguiente


def _core_series(df, b, v_mult, T):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # retorno intra-barra de la barra de impacto candidata
    log_ret_intra = np.log(close / open_)

    # baseline causal: estadisticos de las 200 barras PREVIAS (excluye la barra actual)
    sigma = log_ret_intra.shift(1).rolling(_SIGMA_WINDOW, min_periods=_SIGMA_WINDOW).std()
    vol_median = volume.shift(1).rolling(_VOL_WINDOW, min_periods=_VOL_WINDOW).median()

    threshold = -b * sigma
    vol_ratio = volume / vol_median

    # filtro de regimen estructural
    ma_regime = close.rolling(T, min_periods=T).mean()
    regime_gap = close - ma_regime

    # ATR(20) causal (usa cierre previo para el true range)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(_ATR_WINDOW, min_periods=_ATR_WINDOW).mean()

    return {
        "log_ret_intra": log_ret_intra,
        "sigma": sigma,
        "threshold": threshold,
        "vol_median": vol_median,
        "vol_ratio": vol_ratio,
        "ma_regime": ma_regime,
        "regime_gap": regime_gap,
        "atr20": atr20,
    }


def indicators(df, b, v_mult, T, max_bars, stop_atr):
    core = _core_series(df, b, v_mult, T)
    out = pd.DataFrame(index=df.index)
    out["log_ret_intra"] = core["log_ret_intra"]
    out["sigma"] = core["sigma"]
    out["threshold"] = core["threshold"]
    out["vol_median"] = core["vol_median"]
    out["vol_ratio"] = core["vol_ratio"]
    out["ma_regime"] = core["ma_regime"]
    out["regime_gap"] = core["regime_gap"]
    out["atr20"] = core["atr20"]
    return out


def generate_signals(df, b, v_mult, T, max_bars, stop_atr):
    core = _core_series(df, b, v_mult, T)
    log_ret_intra = core["log_ret_intra"]
    threshold = core["threshold"]
    vol_median = core["vol_median"]
    ma_regime = core["ma_regime"]
    atr20 = core["atr20"]

    n = len(df)
    open_ = df["open"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    volume = df["volume"].to_numpy()

    log_ret_intra_v = log_ret_intra.to_numpy()
    threshold_v = threshold.to_numpy()
    vol_median_v = vol_median.to_numpy()
    ma_regime_v = ma_regime.to_numpy()
    atr20_v = atr20.to_numpy()

    # barra de impacto: caida extrema + volumen de tics extremo + por encima del regimen estructural
    impact_bar = (
        (log_ret_intra_v < threshold_v)
        & (volume > v_mult * vol_median_v)
        & (close > ma_regime_v)
    )
    impact_bar = np.where(np.isnan(threshold_v) | np.isnan(vol_median_v) | np.isnan(ma_regime_v), False, impact_bar)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    target_price = np.nan
    stop_price = np.nan

    pending_impact_idx = None   # indice de la barra de impacto en espera de confirmacion
    pending_low_I = np.nan
    pending_target = np.nan
    pending_deadline = None     # ultimo indice valido para confirmar

    pending_entry_at = None     # indice en el que se debe entrar (apertura)
    pending_atr_ref = np.nan

    for i in range(n):
        if in_position:
            bars_held += 1
            triggered = False
            if close[i] >= target_price:
                triggered = True
            elif not np.isnan(stop_price) and low[i] <= stop_price:
                triggered = True
            elif bars_held >= max_bars:
                triggered = True
            if triggered:
                exits[i] = True
                in_position = False
                target_price = np.nan
                stop_price = np.nan
                bars_held = 0
            continue

        # ejecutar entrada agendada de una confirmacion previa
        if pending_entry_at is not None and i == pending_entry_at:
            entries[i] = True
            in_position = True
            bars_held = 0
            target_price = pending_target
            atr_ref = pending_atr_ref
            stop_price = open_[i] - stop_atr * atr_ref if not np.isnan(atr_ref) else np.nan
            pending_entry_at = None
            pending_target = np.nan
            pending_atr_ref = np.nan
            continue

        # comprobar confirmacion de agotamiento de una barra de impacto pendiente
        if pending_impact_idx is not None:
            if not np.isnan(vol_median_v[i]) and volume[i] < vol_median_v[i] and close[i] >= pending_low_I:
                pending_entry_at = i + 1
                pending_atr_ref = atr20_v[i]
                pending_impact_idx = None
                pending_low_I = np.nan
                pending_target = np.nan
                pending_deadline = None
            elif i >= pending_deadline:
                # ventana de confirmacion agotada sin exito: descartar
                pending_impact_idx = None
                pending_low_I = np.nan
                pending_target = np.nan
                pending_deadline = None

        # buscar nueva barra de impacto solo si no hay una confirmacion en curso
        if pending_impact_idx is None and pending_entry_at is None and impact_bar[i]:
            pending_impact_idx = i
            pending_low_I = low[i]
            pending_target = open_[i]
            pending_deadline = min(i + _CONFIRM_LOOKAHEAD, n - 1)

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s