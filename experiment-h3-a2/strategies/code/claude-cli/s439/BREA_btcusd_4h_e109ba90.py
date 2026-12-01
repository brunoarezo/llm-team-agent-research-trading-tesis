import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_break": (10, 80, "int"),
    "k_reclaim": (1, 6, "int"),
    "exp_atr": (0.5, 3.0, "float"),
    "give_atr": (1.0, 4.0, "float"),
    "atr_len": (5, 40, "int"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    return tr, atr


def indicators(df, n_break, k_reclaim, exp_atr, give_atr, atr_len):
    close = df["close"]
    low = df["low"]

    true_range, atr = _atr(df, atr_len)

    # Nivel de ruptura: mínimo de cierres/mínimos de las n_break barras previas (excluida la actual)
    low_n = pd.concat(
        [close.shift(1).rolling(n_break, min_periods=n_break).min(),
         low.shift(1).rolling(n_break, min_periods=n_break).min()],
        axis=1,
    ).min(axis=1)

    # ATR previo a la barra actual (para evaluar si una barra pasada fue cascada,
    # se compara contra el ATR disponible en ese momento, es decir ATR de la barra anterior a esa)
    atr_prev = atr.shift(1)

    # Marca si la barra actual fue un "barrido": su low perforó el low_n vigente en ese momento,
    # y su rango verdadero fue >= exp_atr veces el ATR previo a ella (cascada de liquidación)
    breached_now = low < low_n
    cascade_now = true_range >= (exp_atr * atr_prev)
    sweep_now = (breached_now & cascade_now).astype(float)

    # ¿hubo un barrido cualificado en alguna de las últimas k_reclaim barras (sin contar la actual)?
    had_recent_sweep = sweep_now.shift(1).rolling(k_reclaim, min_periods=1).max().fillna(0.0)

    # low_n vigente en el momento del barrido más reciente dentro de la ventana:
    # usamos el low_n de la barra de barrido más reciente que cumplió la condición.
    # Aproximación causal: nivel de referencia = low_n actual (ya que low_n varía poco
    # entre barras consecutivas y se recalcula con datos pasados en cada barra).
    level = low_n

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["low_n"] = low_n
    out["true_range"] = true_range
    out["sweep_now"] = sweep_now
    out["had_recent_sweep"] = had_recent_sweep
    out["reclaim_level"] = level
    out["close_above_level"] = (close > level).astype(float)
    return out


def generate_signals(df, n_break, k_reclaim, exp_atr, give_atr, atr_len):
    close = df["close"]
    ind = indicators(df, n_break, k_reclaim, exp_atr, give_atr, atr_len)

    had_recent_sweep = ind["had_recent_sweep"] > 0
    reclaim_level = ind["reclaim_level"]
    close_above = close > reclaim_level

    valid = reclaim_level.notna() & ind["atr"].notna()

    entries = had_recent_sweep & close_above & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_level = np.nan
    max_close_since_entry = -np.inf

    close_vals = close.values
    atr_vals = ind["atr"].values
    level_vals = reclaim_level.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_level = level_vals[i]
                max_close_since_entry = close_vals[i]
        else:
            if close_vals[i] > max_close_since_entry:
                max_close_since_entry = close_vals[i]

            atr_i = atr_vals[i]
            give_back = (not np.isnan(atr_i)) and (
                close_vals[i] < max_close_since_entry - give_atr * atr_i
            )
            failed_reclaim = close_vals[i] < entry_level

            if give_back or failed_reclaim:
                exits_vals[i] = True
                in_position = False
                entry_level = np.nan
                max_close_since_entry = -np.inf

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits