import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "weak_mult": (0.1, 3.0, "float"),
    "hold_bars": (1, 10, "int"),
}


def _weekly_context(df, atr_n):
    """
    Construye, para cada barra, el contexto de "fin de semana" usando
    exclusivamente información de días de calendario estrictamente
    anteriores al día en curso. Nunca se usa el cierre "final" del día
    actual: solo se usan cierres de días ya completados (el día previo
    ya terminó por definición cuando arranca un día nuevo).
    """
    idx = df.index
    dates = np.array([ts.date() for ts in idx])
    unique_dates = np.array(sorted(set(dates)))
    n = len(unique_dates)

    close_by_date = pd.Series(df["close"].values, index=dates)
    high_by_date = pd.Series(df["high"].values, index=dates)
    low_by_date = pd.Series(df["low"].values, index=dates)

    daily_close = close_by_date.groupby(level=0).last().reindex(unique_dates)
    daily_high = high_by_date.groupby(level=0).max().reindex(unique_dates)
    daily_low = low_by_date.groupby(level=0).min().reindex(unique_dates)

    prev_close = daily_close.shift(1)
    tr1 = (daily_high - daily_low).values
    tr2 = (daily_high - prev_close).abs().values
    tr3 = (daily_low - prev_close).abs().values
    tr = np.nanmax(np.vstack([tr1, tr2, tr3]), axis=0)
    tr_s = pd.Series(tr, index=unique_dates)
    # ATR calculado solo con barras diarias ya cerradas (rolling causal).
    atr_daily = tr_s.rolling(atr_n, min_periods=atr_n).mean()

    target_flag = np.zeros(n, dtype=bool)
    friday_close_arr = np.full(n, np.nan)
    thursday_close_arr = np.full(n, np.nan)
    atr_arr = np.full(n, np.nan)

    daily_close_vals = daily_close.values
    atr_daily_vals = atr_daily.values

    for i in range(1, n):
        prev_date = unique_dates[i - 1]
        # El día "objetivo" es el primer día de trading posterior a un
        # viernes (contempla festivos: si el lunes es feriado, el
        # siguiente día de trading disponible sigue calificando).
        if pd.Timestamp(prev_date).weekday() == 4:
            target_flag[i] = True
            friday_close_arr[i] = daily_close_vals[i - 1]
            atr_arr[i] = atr_daily_vals[i - 1]
            if i - 2 >= 0:
                thursday_close_arr[i] = daily_close_vals[i - 2]

    friday_return = friday_close_arr / thursday_close_arr - 1.0
    weak_dist = thursday_close_arr - friday_close_arr

    day_target = dict(zip(map(str, unique_dates), target_flag))
    day_friday_close = dict(zip(map(str, unique_dates), friday_close_arr))
    day_thursday_close = dict(zip(map(str, unique_dates), thursday_close_arr))
    day_atr = dict(zip(map(str, unique_dates), atr_arr))
    day_fret = dict(zip(map(str, unique_dates), friday_return))
    day_wdist = dict(zip(map(str, unique_dates), weak_dist))

    dates_str = [str(d) for d in dates]

    target_bar = pd.Series([day_target[d] for d in dates_str], index=idx).astype(bool)
    friday_close_bar = pd.Series([day_friday_close[d] for d in dates_str], index=idx)
    thursday_close_bar = pd.Series([day_thursday_close[d] for d in dates_str], index=idx)
    atr_bar = pd.Series([day_atr[d] for d in dates_str], index=idx)
    fret_bar = pd.Series([day_fret[d] for d in dates_str], index=idx)
    wdist_bar = pd.Series([day_wdist[d] for d in dates_str], index=idx)

    date_series = pd.Series(dates, index=idx)
    is_first_bar = (date_series != date_series.shift(1))
    is_first_bar.iloc[0] = True

    return {
        "target_day": target_bar,
        "friday_close": friday_close_bar,
        "thursday_close": thursday_close_bar,
        "atr": atr_bar,
        "friday_return": fret_bar,
        "weak_dist": wdist_bar,
        "is_first_bar": is_first_bar,
    }


def indicators(df, atr_n, weak_mult, hold_bars):
    ctx = _weekly_context(df, atr_n)

    out = pd.DataFrame(index=df.index)
    out["friday_close"] = ctx["friday_close"]
    out["thursday_close"] = ctx["thursday_close"]
    out["atr"] = ctx["atr"]
    out["friday_return"] = ctx["friday_return"]
    out["weak_dist"] = ctx["weak_dist"]
    out["weak_threshold"] = weak_mult * ctx["atr"]
    out["target_day"] = ctx["target_day"].astype(float)
    out["is_first_bar"] = ctx["is_first_bar"].astype(float)
    out["hold_bars"] = float(hold_bars)
    return out


def generate_signals(df, atr_n, weak_mult, hold_bars):
    ctx = _weekly_context(df, atr_n)

    weak_cond = ctx["weak_dist"] > (weak_mult * ctx["atr"])
    ret_cond = ctx["friday_return"] < 0.0

    entries = (
        ctx["is_first_bar"]
        & ctx["target_day"]
        & ret_cond.fillna(False)
        & weak_cond.fillna(False)
    )
    entries = entries.fillna(False).astype(bool)

    # Salida transcurridas hold_bars barras desde la entrada. Es una
    # operación puramente causal (desplaza hacia adelante una señal ya
    # conocida), y si no existieran suficientes barras remanentes al
    # final de la serie, simplemente no se genera la salida allí.
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits