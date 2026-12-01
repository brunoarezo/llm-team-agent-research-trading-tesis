import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_disloc": (2, 10, "int"),
    "n_atr": (7, 40, "int"),
    "umbral_disloc": (0.3, 2.5, "float"),
    "hold_bars": (1, 8, "int"),
    "hora_hueco": (20, 23, "int"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n_atr, min_periods=n_atr).mean()


def indicators(df, n_disloc, n_atr, umbral_disloc, hold_bars, hora_hueco):
    atr = _atr(df, n_atr)
    ret_disloc = df["close"] - df["close"].shift(n_disloc)
    disloc_score = ret_disloc / atr.replace(0, np.nan)

    idx_hour = df.index.hour
    # Barra que cierra justo antes de la ventana de mantenimiento:
    # la hora de la barra actual es la anterior a hora_hueco.
    pre_hueco = idx_hour == ((hora_hueco - 1) % 24)
    # Primera barra tras la ventana: la hora es exactamente hora_hueco.
    post_hueco = idx_hour == (hora_hueco % 24)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["disloc_score"] = disloc_score
    out["pre_hueco"] = pre_hueco.astype(int)
    out["post_hueco"] = post_hueco.astype(int)
    return out


def generate_signals(df, n_disloc, n_atr, umbral_disloc, hold_bars, hora_hueco):
    ind = indicators(df, n_disloc, n_atr, umbral_disloc, hold_bars, hora_hueco)

    entries = (ind["pre_hueco"] == 1) & (ind["disloc_score"] < -umbral_disloc)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    close = df["close"].to_numpy()
    atr_vals = ind["atr"].to_numpy()
    is_post = ind["post_hueco"].to_numpy().astype(bool)

    for pos in entry_positions:
        entry_price = close[pos]
        entry_atr = atr_vals[pos]
        # Busca la primera barra de reapertura estrictamente posterior a la entrada.
        reopen_pos = None
        for j in range(pos + 1, n):
            if is_post[j]:
                reopen_pos = j
                break
        if reopen_pos is None:
            continue

        target_pos = min(reopen_pos + hold_bars, n - 1)

        exit_pos = target_pos
        if entry_atr is not None and not np.isnan(entry_atr) and entry_atr > 0:
            for k in range(reopen_pos, target_pos + 1):
                if close[k] - entry_price >= entry_atr:
                    exit_pos = k
                    break

        exits.iloc[exit_pos] = True

    return entries, exits