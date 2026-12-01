import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ref_n": (10, 60, "int"),
    "atr_n": (5, 30, "int"),
    "k_desv": (1.0, 4.0, "float"),
    "k_sal": (0.0, 2.0, "float"),
    "stop_atr": (1.0, 5.0, "float"),
}

# Ventana horaria de baja liquidez (UTC): tramo asiático / hueco entre el
# cierre de Nueva York y la apertura de Londres. Es fija porque define el
# régimen horario de la tesis (provisión de liquidez), no una escala de señal.
HORA_INI = 22
HORA_FIN = 7
HOLD_BARS = 8


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def _in_low_liquidity_window(df):
    hour = df.index.hour
    if HORA_INI <= HORA_FIN:
        mask = (hour >= HORA_INI) & (hour <= HORA_FIN)
    else:
        mask = (hour >= HORA_INI) | (hour <= HORA_FIN)
    return pd.Series(mask, index=df.index)


def indicators(df, ref_n, atr_n, k_desv, k_sal, stop_atr):
    sma_ref = df["close"].rolling(ref_n, min_periods=ref_n).mean()
    atr = _atr(df, atr_n)
    ret_z = (df["close"] - sma_ref) / atr.replace(0, np.nan)
    bar_range = (df["high"] - df["low"]).replace(0, np.nan)
    bar_pos = (df["close"] - df["low"]) / bar_range
    low_liq = _in_low_liquidity_window(df).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma_ref"] = sma_ref
    out["atr"] = atr
    out["ret_z"] = ret_z
    out["bar_pos"] = bar_pos
    out["low_liq_window"] = low_liq
    return out


def generate_signals(df, ref_n, atr_n, k_desv, k_sal, stop_atr):
    ind = indicators(df, ref_n, atr_n, k_desv, k_sal, stop_atr)
    ret_z = ind["ret_z"]
    bar_pos = ind["bar_pos"]
    low_liq = ind["low_liq_window"] > 0.5
    atr = ind["atr"]

    valid = ret_z.notna() & bar_pos.notna() & atr.notna()

    entry_cond = low_liq & (ret_z < -k_desv) & (bar_pos > 0.25) & valid

    n = len(df)
    close = df["close"].to_numpy()
    ret_z_arr = ret_z.to_numpy()
    atr_arr = atr.to_numpy()
    entry_cond_arr = entry_cond.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_close = np.nan
    entry_atr = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            rz = ret_z_arr[i]
            c = close[i]
            exit_now = False

            if not np.isnan(rz) and rz > -k_sal:
                exit_now = True

            if (
                not np.isnan(c)
                and not np.isnan(entry_close)
                and not np.isnan(entry_atr)
                and c < entry_close - stop_atr * entry_atr
            ):
                exit_now = True

            if bars_held >= HOLD_BARS:
                exit_now = True

            if exit_now:
                exits_arr[i] = True
                in_position = False
                entry_close = np.nan
                entry_atr = np.nan
                bars_held = 0
        else:
            if entry_cond_arr[i]:
                entries_arr[i] = True
                in_position = True
                entry_close = close[i]
                entry_atr = atr_arr[i]
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits