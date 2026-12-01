import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_ref": (20, 100, "int"),
    "pct_liquidez": (0.05, 0.40, "float"),
    "k_sigma": (1.0, 3.5, "float"),
    "hold_max": (5, 60, "int"),
}


def _core(df, n_ref, pct_liquidez, k_sigma, hold_max):
    close = df["close"]
    volume = df["volume"]

    # --- Retornos y su dispersión reciente (solo pasado: shift(1)) ---
    returns = close.pct_change()
    ret_std = returns.rolling(n_ref, min_periods=n_ref).std().shift(1)

    # --- Condición de liquidez deprimida, medida con volumen de tics ---
    vol_threshold = volume.rolling(n_ref, min_periods=n_ref).quantile(pct_liquidez).shift(1)
    vol_median = volume.rolling(n_ref, min_periods=n_ref).median().shift(1)

    liquidity_low = volume < vol_threshold
    extreme_down = returns < (-k_sigma * ret_std)

    entry_mask = (liquidity_low & extreme_down).fillna(False)

    # --- Barras transcurridas desde la última entrada (solo pasado, vía ffill) ---
    pos = pd.Series(np.arange(len(df)), index=df.index)
    last_entry_pos = pos.where(entry_mask).ffill()
    bars_since_entry = pos - last_entry_pos  # NaN antes de la primera entrada

    # --- Nivel de recuperación: cierre previo a la barra de entrada, sostenido con ffill ---
    anchor = close.shift(1).where(entry_mask)
    anchor_ffill = anchor.ffill()

    recovered = close >= anchor_ffill
    liquidity_back = (volume > vol_median) & (bars_since_entry >= 2)
    max_hold_reached = bars_since_entry >= hold_max

    exit_mask = (recovered | liquidity_back | max_hold_reached).fillna(False)
    # nunca salir en la misma barra de entrada
    exit_mask = exit_mask & (bars_since_entry.fillna(-1) > 0)

    return {
        "returns": returns,
        "ret_std": ret_std,
        "vol_threshold": vol_threshold,
        "vol_median": vol_median,
        "bars_since_entry": bars_since_entry,
        "anchor_ffill": anchor_ffill,
        "entry_mask": entry_mask,
        "exit_mask": exit_mask,
    }


def indicators(df, n_ref, pct_liquidez, k_sigma, hold_max):
    core = _core(df, n_ref, pct_liquidez, k_sigma, hold_max)
    return pd.DataFrame(
        {
            "returns": core["returns"],
            "ret_std": core["ret_std"],
            "vol_threshold": core["vol_threshold"],
            "vol_median": core["vol_median"],
            "bars_since_entry": core["bars_since_entry"],
            "anchor_ffill": core["anchor_ffill"],
        },
        index=df.index,
    )


def generate_signals(df, n_ref, pct_liquidez, k_sigma, hold_max):
    core = _core(df, n_ref, pct_liquidez, k_sigma, hold_max)
    entries = core["entry_mask"].astype(bool)
    exits = core["exit_mask"].astype(bool)
    return entries, exits