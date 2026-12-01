import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hold_bars": (6, 14, "int"),
    "umbral_tp": (0.5, 3.0, "float"),
    "atr_periodo": (10, 30, "int"),
    "umbral_ret_semanal": (0.0, 0.02, "float"),
}


def _week_friday_close(df):
    """Serie: cierre del viernes de la semana anterior a la barra actual,
    conocido en todo momento sin usar datos futuros."""
    dow = df.index.dayofweek  # lunes=0 ... domingo=6
    iso_week = df.index.isocalendar().week.values
    iso_year = df.index.isocalendar().year.values
    week_id = iso_year.astype(np.int64) * 100 + iso_week.astype(np.int64)

    close = df["close"].values
    is_friday = (dow == 4)

    # último cierre de viernes observado hasta (e incluyendo) la barra actual
    last_friday_close = np.full(len(df), np.nan)
    last_val = np.nan
    for i in range(len(df)):
        if is_friday[i]:
            last_val = close[i]
        last_friday_close[i] = last_val

    s_last_friday = pd.Series(last_friday_close, index=df.index)
    s_week_id = pd.Series(week_id, index=df.index)

    # cierre del viernes correspondiente a la semana ANTERIOR a la de cada barra:
    # tomamos, para cada semana, el último valor de last_friday_close conocido
    # al cierre del viernes de esa semana, y lo desplazamos una semana hacia
    # adelante (esto usa solo información pasada respecto a la barra actual).
    df_tmp = pd.DataFrame({"week_id": s_week_id, "last_friday": s_last_friday})
    weekly_friday = df_tmp.groupby("week_id")["last_friday"].last()
    weekly_friday_shifted = weekly_friday.shift(1)  # semana anterior

    prev_week_friday_close = df_tmp["week_id"].map(weekly_friday_shifted)
    prev_week_friday_close.index = df.index
    return prev_week_friday_close.astype(float)


def _prior_week_return(df, prev_friday_close):
    """Retorno semanal previo: cierre viernes semana N-1 vs cierre viernes
    semana N-2, disponible ya en las barras de la semana N (sin lookahead)."""
    dow = df.index.dayofweek
    iso_week = df.index.isocalendar().week.values
    iso_year = df.index.isocalendar().year.values
    week_id = iso_year.astype(np.int64) * 100 + iso_week.astype(np.int64)
    s_week_id = pd.Series(week_id, index=df.index)

    df_tmp = pd.DataFrame({"week_id": s_week_id, "pf": prev_friday_close})
    weekly_pf = df_tmp.groupby("week_id")["pf"].last()
    # pf de la semana N es el cierre del viernes de la semana N-1.
    # el retorno "semana anterior a la actual" (N-1 vs N-2) es:
    weekly_ret = weekly_pf.pct_change(1)
    weekly_ret_mapped = df_tmp["week_id"].map(weekly_ret)
    weekly_ret_mapped.index = df.index
    return weekly_ret_mapped.astype(float)


def indicators(df, hold_bars, umbral_tp, atr_periodo, umbral_ret_semanal):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean()

    prev_friday_close = _week_friday_close(df)
    prior_week_return = _prior_week_return(df, prev_friday_close)

    dow = df.index.dayofweek
    iso_week = df.index.isocalendar().week.values
    iso_year = df.index.isocalendar().year.values
    week_id = iso_year.astype(np.int64) * 100 + iso_week.astype(np.int64)
    s_week_id = pd.Series(week_id, index=df.index)
    is_new_week_first_bar = (s_week_id != s_week_id.shift(1)).fillna(True)
    is_monday = pd.Series(dow == 0, index=df.index)
    is_monday_first_bar = is_monday & is_new_week_first_bar

    dist_to_friday_close_atr = (close - prev_friday_close) / atr.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "atr": atr,
            "prev_friday_close": prev_friday_close,
            "prior_week_return": prior_week_return,
            "is_monday_first_bar": is_monday_first_bar.astype(float),
            "dist_to_friday_close_atr": dist_to_friday_close_atr,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hold_bars, umbral_tp, atr_periodo, umbral_ret_semanal):
    ind = indicators(df, hold_bars, umbral_tp, atr_periodo, umbral_ret_semanal)

    close = df["close"]
    atr = ind["atr"]
    prev_friday_close = ind["prev_friday_close"]
    prior_week_return = ind["prior_week_return"]
    is_monday_first_bar = ind["is_monday_first_bar"] > 0.5

    weakness = close < prev_friday_close
    bad_prior_week = prior_week_return < -abs(umbral_ret_semanal)

    entries = (
        is_monday_first_bar
        & weakness
        & bad_prior_week
        & prev_friday_close.notna()
        & prior_week_return.notna()
        & atr.notna()
    )

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.values)

    close_vals = close.values
    atr_vals = atr.values
    friday_vals = prev_friday_close.values

    for i in entry_idx:
        target_price = friday_vals[i] + umbral_tp * atr_vals[i] if not math.isnan(atr_vals[i]) else np.nan
        exit_j = None
        max_j = min(i + hold_bars, n - 1)
        for j in range(i + 1, max_j + 1):
            if not math.isnan(target_price) and close_vals[j] >= target_price:
                exit_j = j
                break
        if exit_j is None:
            exit_j = max_j
        exits.iloc[exit_j] = True

    return entries, exits