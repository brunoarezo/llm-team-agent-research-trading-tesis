import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_ret": (0.005, 0.05, "float"),   # umbral de caida semanal (viernes vs viernes anterior) para gatillar la compra
    "hold_bars": (6, 48, "int"),            # barras (horas) maximas que se mantiene la posicion tras la reapertura
    "atr_n": (5, 30, "int"),                 # periodo del ATR usado para el nivel de recuperacion
    "margin_atr": (0.0, 3.0, "float"),      # margen en multiplos de ATR sobre el close del viernes para salida anticipada
}


def _weekly_ret_sem(df, atr_n, margin_atr):
    """Construye, de forma causal, el retorno semanal previo (ret_sem), el close
    del viernes de la semana previa y el nivel de recuperacion (close_viernes +
    margin_atr*ATR). Semana definida Domingo->Sabado (freq 'W-SAT')."""
    close = df["close"]
    high = df["high"]
    low = df["low"]

    week_id = pd.Series(df.index.to_period("W-SAT"), index=df.index)

    # Cierre de cada semana completa (ultimo close observado dentro de esa semana).
    weekly_close = close.groupby(week_id).last()
    # Retorno de la semana P respecto a la semana P-1 (solo usa cierres semanales pasados).
    weekly_ret = weekly_close / weekly_close.shift(1) - 1.0

    # Para cada barra, la semana previa a la suya (ya cerrada por completo cuando
    # empieza la semana actual).
    prev_week_id = week_id - 1

    ret_sem = prev_week_id.map(weekly_ret)
    prev_week_close = prev_week_id.map(weekly_close)

    # ATR causal (sin center=True, sin datos futuros).
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    recovery_level = prev_week_close + margin_atr * atr

    # Primera barra de cada semana (comparacion solo contra la barra anterior).
    is_week_first_bar = week_id.ne(week_id.shift(1)).fillna(True)

    weekday = pd.Series(df.index.dayofweek, index=df.index)
    weekday_ok = weekday.isin([0, 6])  # Lunes=0, Domingo=6

    return ret_sem, atr, prev_week_close, recovery_level, is_week_first_bar, weekday_ok


def indicators(df, umbral_ret, hold_bars, atr_n, margin_atr):
    ret_sem, atr, prev_week_close, recovery_level, is_week_first_bar, weekday_ok = _weekly_ret_sem(
        df, atr_n, margin_atr
    )

    out = pd.DataFrame(index=df.index)
    out["ret_sem"] = ret_sem
    out["atr"] = atr
    out["prev_week_close"] = prev_week_close
    out["recovery_level"] = recovery_level
    out["is_week_first_bar"] = is_week_first_bar.astype(int)
    out["weekday_ok"] = weekday_ok.astype(int)
    out["umbral_ret_neg"] = -umbral_ret
    out["hold_bars_param"] = hold_bars
    return out


def generate_signals(df, umbral_ret, hold_bars, atr_n, margin_atr):
    ind = indicators(df, umbral_ret, hold_bars, atr_n, margin_atr)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entries_cond = (
        (ind["is_week_first_bar"] == 1)
        & (ind["weekday_ok"] == 1)
        & (ind["ret_sem"] < -umbral_ret)
    )

    close_vals = df["close"].to_numpy()
    level_vals = ind["recovery_level"].to_numpy()
    entry_positions = np.flatnonzero(entries_cond.to_numpy())

    n = len(df)
    last_exit_pos = -1

    for pos in entry_positions:
        if pos <= last_exit_pos:
            # aun en posicion de una entrada previa: no se abre una nueva
            continue

        entries.iloc[pos] = True

        level = level_vals[pos]
        max_hold_pos = min(pos + hold_bars, n - 1)
        exit_pos = max_hold_pos  # salida forzada por tiempo, por defecto

        for j in range(pos + 1, max_hold_pos + 1):
            if not math.isnan(level) and close_vals[j] >= level:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True
        last_exit_pos = exit_pos

    return entries, exits