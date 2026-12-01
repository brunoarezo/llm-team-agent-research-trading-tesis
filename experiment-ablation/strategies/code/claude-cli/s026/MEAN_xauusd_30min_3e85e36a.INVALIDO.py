import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (0.3, 2.5, "float"),
    "vol_mult": (1.0, 2.0, "float"),
    "n_bars_exit": (4, 20, "int"),
    "stop_mult": (0.5, 3.0, "float"),
    "margin_mult": (0.05, 0.6, "float"),
}

_ATR_PERIOD = 20  # fijo, según la idea (ATR30 sobre 20 barras de 30min)
_VOL_LOOKBACK = 40  # sesiones previas para la mediana de volumen del fixing


def indicators(df, k, vol_mult, n_bars_exit, stop_mult, margin_mult):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # ATR causal (True Range con cierre previo, media móvil de _ATR_PERIOD barras)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()

    # ATR conocido antes de la apertura de la barra actual (para tamaño de stop/target)
    atr_signal = atr.shift(1)

    # Barra de fijación de la tarde de Londres: 14:30-15:00 UTC (barra indexada por su apertura)
    fixing_mask = (df.index.hour == 14) & (df.index.minute == 30)

    # Desplazamiento normalizado por ATR sobre la barra de fijación
    r = (close - open_) / atr

    # Volumen de la barra de fijación vs mediana de las últimas _VOL_LOOKBACK sesiones
    # a esa misma hora, excluyendo la barra actual (causal).
    fixing_volume = volume.where(fixing_mask)
    fixing_only = fixing_volume.dropna()
    median_fixing_vol = (
        fixing_only.rolling(_VOL_LOOKBACK, min_periods=5).median().shift(1)
    )
    median_fixing_vol_full = median_fixing_vol.reindex(df.index)
    vol_ratio = volume / median_fixing_vol_full

    # Open de la barra de fijación, disponible en la barra siguiente (donde se entra)
    fixing_open_next = open_.shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_signal"] = atr_signal
    out["r"] = r
    out["vol_ratio"] = vol_ratio
    out["fixing_mask"] = fixing_mask
    out["fixing_open_next"] = fixing_open_next
    return out


def generate_signals(df, k, vol_mult, n_bars_exit, stop_mult, margin_mult):
    ind = indicators(df, k, vol_mult, n_bars_exit, stop_mult, margin_mult)

    r = ind["r"]
    vol_ratio = ind["vol_ratio"]
    fixing_mask = ind["fixing_mask"]
    atr_signal = ind["atr_signal"]
    fixing_open_next = ind["fixing_open_next"]

    # Condición evaluada al cierre de la barra de fijación
    cond_fixing = fixing_mask & (r < -k) & (vol_ratio > vol_mult)
    cond_fixing = cond_fixing.fillna(False)

    # Se opera en la apertura de la barra siguiente (shift hacia adelante en el tiempo,
    # implementado con shift(1) que solo usa información pasada respecto a esa barra)
    entry_candidate = cond_fixing.shift(1).fillna(False).astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    low = df["low"].to_numpy()
    high = df["high"].to_numpy()
    open_ = df["open"].to_numpy()
    entry_candidate_arr = entry_candidate.to_numpy()
    atr_signal_arr = atr_signal.to_numpy()
    target_ref_arr = fixing_open_next.to_numpy()

    in_pos = False
    stop_price = np.nan
    target_price = np.nan
    bars_held = 0

    for i in range(n):
        if in_pos:
            bars_held += 1
            hit_stop = low[i] <= stop_price
            hit_target = high[i] >= target_price
            time_up = bars_held >= n_bars_exit
            if hit_stop or hit_target or time_up:
                exits.iloc[i] = True
                in_pos = False
        else:
            if entry_candidate_arr[i]:
                atr_i = atr_signal_arr[i]
                ref_i = target_ref_arr[i]
                if not math.isnan(atr_i) and not math.isnan(ref_i):
                    entries.iloc[i] = True
                    in_pos = True
                    bars_held = 0
                    entry_price = open_[i]
                    stop_price = entry_price - stop_mult * atr_i
                    target_price = ref_i + margin_mult * atr_i

    return entries, exits