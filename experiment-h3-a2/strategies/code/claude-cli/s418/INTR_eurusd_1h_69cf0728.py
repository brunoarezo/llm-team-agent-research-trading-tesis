import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (15, 23, "int"),
    "barras_sesion": (3, 14, "int"),
    "pct_debil": (10, 60, "float"),
    "lookback": (150, 1200, "int"),
    "hold": (2, 20, "int"),
}


def indicators(df, hora_entrada, barras_sesion, pct_debil, lookback, hold):
    close = df["close"]

    # Retorno acumulado de las barras_sesion barras inmediatamente anteriores
    # (usando solo información hasta la barra actual, cerrada).
    ret_sesion = close / close.shift(barras_sesion) - 1.0

    # Percentil rolling de ese retorno acumulado dentro de las últimas
    # `lookback` barras (solo pasado, sin look-ahead).
    def _rolling_rank_pct(s, window):
        def _rank_last(x):
            if np.isnan(x[-1]):
                return np.nan
            valid = x[~np.isnan(x)]
            if len(valid) < 2:
                return np.nan
            return (valid < x[-1]).sum() / (len(valid) - 1) * 100.0

        return s.rolling(window=window, min_periods=max(10, window // 5)).apply(
            _rank_last, raw=True
        )

    rank_pct = _rolling_rank_pct(ret_sesion, lookback)

    is_server_hour = df.index.hour == hora_entrada

    out = pd.DataFrame(index=df.index)
    out["ret_sesion"] = ret_sesion
    out["rank_pct"] = rank_pct
    out["is_entry_hour"] = is_server_hour.astype(float)
    out["pct_debil"] = float(pct_debil)
    return out


def generate_signals(df, hora_entrada, barras_sesion, pct_debil, lookback, hold):
    ind = indicators(df, hora_entrada, barras_sesion, pct_debil, lookback, hold)

    is_entry_hour = df.index.hour == hora_entrada
    sesion_negativa = ind["ret_sesion"] < 0
    debil = ind["rank_pct"] <= pct_debil

    entries = (is_entry_hour & sesion_negativa & debil).fillna(False)

    n = len(df)
    exit_idx = np.zeros(n, dtype=bool)
    entry_positions = np.where(entries.to_numpy())[0]
    for pos in entry_positions:
        target = pos + hold
        if target < n:
            exit_idx[target] = True

    exits = pd.Series(exit_idx, index=df.index)

    return entries, exits