import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_thr": (0.001, 0.02, "float"),
    "vol_len": (5, 40, "int"),
    "vol_pct": (0.50, 0.95, "float"),
    "hold_bars": (2, 12, "int"),
    "lookback_weeks": (10, 60, "int"),
}


def _week_start_flags(index):
    # Marca True en la primera barra de cada semana ISO (lunes de la barra actual).
    iso_year = index.isocalendar().year.values
    iso_week = index.isocalendar().week.values
    week_id = iso_year.astype(np.int64) * 100 + iso_week.astype(np.int64)
    week_id = pd.Series(week_id, index=index)
    is_new_week = week_id.ne(week_id.shift(1))
    is_new_week.iloc[0] = True
    return week_id, is_new_week


def indicators(df, ret_thr, vol_len, vol_pct, hold_bars, lookback_weeks):
    close = df["close"]
    dow = df.index.dayofweek  # lunes=0 ... viernes=4

    week_id, is_new_week = _week_start_flags(df.index)

    # Cierre de la última barra de la semana ANTERIOR (viernes previo cerrado),
    # propagado hacia adelante solo con información ya conocida (shift(1) del último close
    # visto antes de que empiece la semana actual).
    prev_week_close = close.shift(1).where(is_new_week).ffill()

    # Retorno acumulado desde el cierre del viernes anterior hasta la barra actual (ya cerrada).
    week_return = close / prev_week_close - 1.0

    # Volatilidad realizada de vol_len barras (retornos pasados, sin mirar al futuro).
    bar_ret = close.pct_change()
    realized_vol = bar_ret.rolling(vol_len, min_periods=vol_len).std()

    # Percentil histórico de la vol actual dentro de su propia distribución pasada,
    # calculado de forma expansiva/rolling usando solo datos hasta la barra actual.
    vol_window = lookback_weeks * 20  # aprox. barras en lookback_weeks semanas a 2h (ajustable, no exacto)
    vol_window = max(vol_window, vol_len * 3)

    def _rolling_rank(x):
        if len(x) == 0 or np.isnan(x[-1]):
            return np.nan
        last = x[-1]
        valid = x[~np.isnan(x)]
        if len(valid) == 0:
            return np.nan
        return (valid <= last).sum() / len(valid)

    vol_rank = realized_vol.rolling(vol_window, min_periods=vol_len).apply(
        _rolling_rank, raw=True
    )

    # Marca de barra de miércoles: última barra observada de cada día de la semana
    # (día ya cerrado -> se confirma solo cuando cambia el día).
    is_wednesday = pd.Series(dow == 2, index=df.index)
    day_id = pd.Series(df.index.date, index=df.index)
    day_changes_next = day_id.ne(day_id.shift(-1))  # última barra del día actual
    is_last_wed_bar_raw = is_wednesday & day_changes_next

    # Para no usar información futura (day_changes_next mira 1 barra adelante),
    # la señal de "miércoles cerrado confirmado" solo puede usarse UNA VEZ que esa
    # barra ya quedó en el pasado, es decir, se confirma en la SIGUIENTE barra
    # (la del jueves), momento en el que el miércoles ya cerró de verdad.
    is_last_wed_bar_confirmed = is_last_wed_bar_raw.shift(1).fillna(False).astype(bool)

    # Última barra del viernes, confirmada de la misma manera (solo se conoce
    # con certeza al llegar la barra siguiente, ya en la semana entrante).
    is_friday = pd.Series(dow == 4, index=df.index)
    is_last_fri_bar_raw = is_friday & day_changes_next
    is_last_fri_bar_confirmed = is_last_fri_bar_raw.shift(1).fillna(False).astype(bool)

    ind = pd.DataFrame(
        {
            "week_return": week_return,
            "realized_vol": realized_vol,
            "vol_rank": vol_rank,
            "is_last_wed_bar_confirmed": is_last_wed_bar_confirmed.astype(float),
            "is_last_fri_bar_confirmed": is_last_fri_bar_confirmed.astype(float),
            "dow": dow,
        },
        index=df.index,
    )
    return ind


def generate_signals(df, ret_thr, vol_len, vol_pct, hold_bars, lookback_weeks):
    ind = indicators(df, ret_thr, vol_len, vol_pct, hold_bars, lookback_weeks)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    is_wed_confirmed = ind["is_last_wed_bar_confirmed"].astype(bool).values
    is_fri_confirmed = ind["is_last_fri_bar_confirmed"].astype(bool).values
    week_return = ind["week_return"].values
    vol_rank = ind["vol_rank"].values

    entry_cond = (
        is_wed_confirmed
        & (week_return < -ret_thr)
        & (vol_rank > vol_pct)
    )

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            reached_hold = bars_since_entry >= hold_bars
            if reached_hold and (is_fri_confirmed[i] or bars_since_entry >= hold_bars):
                # Sale en cuanto se cumplen hold_bars, o al llegar la barra
                # confirmada de fin de viernes si ya se cumplió el mínimo de barras.
                if reached_hold:
                    exits_arr[i] = True
                    in_position = False
                    bars_since_entry = 0

        if (not in_position) and entry_cond[i]:
            entries_arr[i] = True
            in_position = True
            bars_since_entry = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits