import numpy as np
import pandas as pd

PARAM_SPACE = {
    "umbral_ret": (0.1, 3.0, "float"),   # % de caída semanal previa exigida (fortaleza del franco)
    "n_ancla": (10, 60, "int"),          # barras de 4h para la media móvil de referencia (~1.5 a 10 días)
    "hold_bars": (1, 18, "int"),         # barras de 4h que se mantiene la posición como máximo
    "take_pct": (0.1, 3.0, "float"),     # % de movimiento (a favor o en contra) que cierra antes de tiempo
}


def indicators(df, umbral_ret, n_ancla, hold_bars, take_pct):
    close = df["close"]
    n = len(df)

    dow = pd.Series(df.index.dayofweek, index=df.index)

    # Primera barra del lunes: dow==0 y la barra anterior (dato ya cerrado) no era lunes.
    is_monday_first = (dow == 0) & (dow.shift(1) != 0)
    is_monday_first = is_monday_first.fillna(False)

    # Media móvil trailing (solo usa barras pasadas y la actual, sin centrar).
    sma = close.rolling(window=n_ancla, min_periods=n_ancla).mean()

    # Al cierre de la primera barra del lunes, el "close del último viernes" es
    # simplemente el close de la barra inmediatamente anterior (ya cerrada).
    last_friday_close_all = close.shift(1)
    sma_last_friday_all = sma.shift(1)

    monday_idx = df.index[is_monday_first]

    last_friday_close = pd.Series(np.nan, index=df.index)
    prev_week_friday_close = pd.Series(np.nan, index=df.index)
    sma_last_friday = pd.Series(np.nan, index=df.index)
    week_return = pd.Series(np.nan, index=df.index)
    below_sma = pd.Series(False, index=df.index)

    if len(monday_idx) > 0:
        lf_vals = last_friday_close_all.loc[monday_idx]   # una fila por semana, en orden cronologico
        sma_vals = sma_last_friday_all.loc[monday_idx]

        # Cierre del viernes de la semana anterior a la ultima: desplazar UNA semana
        # hacia atras dentro de la sub-serie semanal (dato de una semana previa = pasado).
        prev_lf_vals = lf_vals.shift(1)

        wk_ret = (lf_vals / prev_lf_vals) - 1.0

        last_friday_close.loc[monday_idx] = lf_vals.values
        prev_week_friday_close.loc[monday_idx] = prev_lf_vals.values
        sma_last_friday.loc[monday_idx] = sma_vals.values
        week_return.loc[monday_idx] = wk_ret.values
        below_sma.loc[monday_idx] = (lf_vals < sma_vals).fillna(False).values

    entry_condition = pd.Series(False, index=df.index)
    entry_condition.loc[monday_idx] = (
        (week_return.loc[monday_idx] < -(umbral_ret / 100.0))
        & below_sma.loc[monday_idx]
    ).fillna(False)

    out = pd.DataFrame(
        {
            "dow": dow,
            "is_monday_first": is_monday_first,
            "sma": sma,
            "last_friday_close": last_friday_close,
            "prev_week_friday_close": prev_week_friday_close,
            "sma_last_friday": sma_last_friday,
            "week_return": week_return,
            "below_sma": below_sma,
            "entry_condition": entry_condition,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_ret, n_ancla, hold_bars, take_pct):
    ind = indicators(df, umbral_ret, n_ancla, hold_bars, take_pct)

    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_condition = ind["entry_condition"].fillna(False).to_numpy()
    close_vals = close.to_numpy()

    take_frac = take_pct / 100.0

    in_position = False
    entry_price = 0.0
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if entry_condition[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            ret = (close_vals[i] / entry_price) - 1.0
            if bars_in_pos >= hold_bars or abs(ret) >= take_frac:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                entry_price = 0.0

    return entries, exits