import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (0.5, 2.5, "float"),
    "w": (5, 60, "int"),
    "hold_s": (1, 6, "int"),
}


def _sesiones_20h(df):
    """Sub-serie de cierres en las barras cuya hora de broker es 20:00,
    en orden cronologico. Es la unica base para condicion/entrada/salida."""
    hour = df.index.hour
    is20 = hour == 20
    ts20 = df.index[is20]
    close20 = df.loc[ts20, "close"]
    return close20


def indicators(df, k, w, hold_s):
    close20 = _sesiones_20h(df)

    # R(d): retorno de cierre de 20:00 respecto al cierre de 20:00 del dia
    # anterior con barra de 20:00 (no usa 12:00 ni 16:00).
    R = close20.pct_change()

    # A(d): media de |R| sobre las w sesiones anteriores a d, todas cerradas.
    # shift(1) antes del rolling garantiza que A(d) no incluye R(d) (causal).
    absR = R.abs()
    A = absR.shift(1).rolling(window=w, min_periods=w).mean()

    threshold = -k * A  # umbral de entrada para R(d)

    out = pd.DataFrame(index=df.index)
    out["close20"] = close20.reindex(df.index)
    out["R"] = R.reindex(df.index)
    out["A"] = A.reindex(df.index)
    out["entry_threshold"] = threshold.reindex(df.index)
    return out


def generate_signals(df, k, w, hold_s):
    close20 = _sesiones_20h(df)

    R = close20.pct_change()
    absR = R.abs()
    A = absR.shift(1).rolling(window=w, min_periods=w).mean()

    entry_cond = (R <= (-k * A)).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    hold_target = int(min(hold_s, 6))  # tope duro de 6 sesiones
    ts_list = list(close20.index)

    pos_open = False
    entry_pos = -1
    entry_price = None

    for pos in range(len(ts_list)):
        ts = ts_list[pos]

        if not pos_open:
            # Solo puede entrar en una barra de 20:00 de sesion ya cerrada,
            # usando exclusivamente R(d) y A(d) causales.
            if entry_cond.loc[ts]:
                pos_open = True
                entry_pos = pos
                entry_price = close20.loc[ts]
                entries.loc[ts] = True
        else:
            days_held = pos - entry_pos
            a_today = A.loc[ts]
            price_today = close20.loc[ts]

            stop_triggered = (
                not pd.isna(a_today)
                and price_today <= entry_price - 2.5 * a_today
            )

            if stop_triggered or days_held >= hold_target:
                exits.loc[ts] = True
                pos_open = False

    return entries, exits