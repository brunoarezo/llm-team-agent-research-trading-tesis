import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_panico": (0.5, 3.0, "float"),
    "n_std": (10, 40, "int"),
    "atr_period": (5, 30, "int"),
    "atr_window": (50, 150, "int"),
    "atr_pctl": (0.70, 0.98, "float"),
}

# Horas de barra (asumiendo timestamps en hora de mercado ET, barras etiquetadas
# al inicio del intervalo): la barra "9" cubre 9:00-10:00 (contiene la apertura
# 9:30) y la barra "15" cubre 15:00-16:00 (contiene el cierre 16:00). No son
# parámetros libres: son un hecho estructural del calendario de mercado, no
# parte de la tesis a optimizar.
HOUR_OPEN = 9
HOUR_CLOSE = 15


def _daily_aggregates(df, k_panico, n_std, atr_period, atr_window, atr_pctl):
    hour = df.index.hour
    date = pd.Series(df.index.normalize(), index=df.index)

    regular_mask = (hour >= HOUR_OPEN) & (hour <= HOUR_CLOSE)
    reg_df = df.loc[regular_mask]
    reg_date = date.loc[regular_mask]
    is_last_bar = reg_df.index.hour == HOUR_CLOSE

    # Agregados diarios construidos solo con barras de sesion regular ya
    # observadas hasta el momento (nunca con barras futuras).
    day_open = reg_df.groupby(reg_date)["open"].first()
    day_close = reg_df.groupby(reg_date)["close"].last()
    day_high = reg_df.groupby(reg_date)["high"].max()
    day_low = reg_df.groupby(reg_date)["low"].min()
    days = day_open.index

    # Retorno intrabarra (close/open - 1) de cada hora de la sesion regular.
    bar_ret = (reg_df["close"] - reg_df["open"]) / reg_df["open"]

    last_hour_ret = bar_ret[is_last_bar].groupby(reg_date[is_last_bar]).first()
    rest_mean_ret = bar_ret[~is_last_bar].groupby(reg_date[~is_last_bar]).mean()
    last_hour_ret = last_hour_ret.reindex(days)
    rest_mean_ret = rest_mean_ret.reindex(days)

    sess_ret = (day_close - day_open) / day_open

    # Desviacion tipica de retornos de sesion de los ultimos n_std dias,
    # calculada solo con dias PREVIOS (shift(1)) para no autorreferenciar el dia actual.
    std_n = sess_ret.rolling(int(n_std), min_periods=int(n_std)).std().shift(1)
    panic_threshold = -float(k_panico) * std_n

    # ATR(atr_period) diario y su percentil (atr_pctl) de los ultimos atr_window
    # dias PREVIOS (shift(1)), comparado contra el ATR del dia actual (ya
    # observable por completo al llegar a la ultima barra de la sesion).
    prev_close = day_close.shift(1)
    tr = pd.concat(
        [
            day_high - day_low,
            (day_high - prev_close).abs(),
            (day_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(int(atr_period), min_periods=int(atr_period)).mean()
    atr_pctl_threshold = (
        atr.rolling(int(atr_window), min_periods=int(atr_window))
        .quantile(float(atr_pctl))
        .shift(1)
    )

    daily = pd.DataFrame(
        {
            "last_hour_ret": last_hour_ret,
            "rest_mean_ret": rest_mean_ret,
            "sess_ret": sess_ret,
            "std_n": std_n,
            "panic_threshold": panic_threshold,
            "atr": atr,
            "atr_pctl_threshold": atr_pctl_threshold,
        }
    )
    return daily, date


def indicators(df, k_panico, n_std, atr_period, atr_window, atr_pctl):
    daily, date = _daily_aggregates(
        df, k_panico, n_std, atr_period, atr_window, atr_pctl
    )

    hour = df.index.hour
    last_bar_mask = hour == HOUR_CLOSE

    cols = {}
    for col in daily.columns:
        mapped = date.map(daily[col]).values
        cols[col] = np.where(last_bar_mask, mapped, np.nan)

    return pd.DataFrame(cols, index=df.index)


def generate_signals(df, k_panico, n_std, atr_period, atr_window, atr_pctl):
    daily, date = _daily_aggregates(
        df, k_panico, n_std, atr_period, atr_window, atr_pctl
    )

    hour = df.index.hour
    last_bar_mask = hour == HOUR_CLOSE
    open_bar_mask = hour == HOUR_OPEN

    last_hour_ret = date.map(daily["last_hour_ret"])
    rest_mean_ret = date.map(daily["rest_mean_ret"])
    sess_ret = date.map(daily["sess_ret"])
    panic_threshold = date.map(daily["panic_threshold"])
    atr = date.map(daily["atr"])
    atr_pctl_threshold = date.map(daily["atr_pctl_threshold"])

    # (a) cierre de sesion con presion vendedora terminal:
    # ultima hora negativa o peor que la media del resto de la sesion.
    filtro_a = last_hour_ret < np.maximum(rest_mean_ret, 0.0)
    # (b) no es un dia de panico: el retorno de la sesion completa no cae
    # por debajo de -k_panico desviaciones tipicas de los ultimos n_std dias.
    filtro_b = sess_ret > panic_threshold
    # (c) regimen de volatilidad no extremo: ATR diario por debajo de su
    # percentil atr_pctl de los ultimos atr_window dias.
    filtro_c = atr < atr_pctl_threshold

    valid = (filtro_a & filtro_b & filtro_c).fillna(False)

    entries = pd.Series(last_bar_mask & valid.to_numpy(), index=df.index)
    exits = pd.Series(open_bar_mask, index=df.index)

    return entries.fillna(False), exits.fillna(False)