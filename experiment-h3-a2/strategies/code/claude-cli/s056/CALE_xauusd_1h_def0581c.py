import pandas as pd
import numpy as np

PARAM_SPACE = {
    "H_in": (18, 23, "int"),        # hora de inicio de la ventana asiática (hora del dato)
    "H_out": (3, 9, "int"),         # hora de apertura de la sesión europea (salida)
    "K": (1, 10, "int"),            # barras hacia atrás para medir el retorno previo
    "vol_window": (10, 60, "int"),  # nº de ocurrencias históricas (mismo hour-of-day) para la mediana de volumen
    "vol_mult": (0.5, 1.5, "float"),# multiplicador sobre la mediana de volumen para el filtro de liquidez fina
}


def _hour_of_day(df):
    return df.index.hour


def indicators(df, H_in, H_out, K, vol_window, vol_mult):
    hour = _hour_of_day(df)

    # Retorno de las últimas K barras, causal (solo usa close actual y K barras atrás)
    ret_K = df["close"].pct_change(K)

    # Mediana de volumen para la MISMA hora del día, calculada solo con ocurrencias
    # pasadas (rolling dentro de cada grupo de hora + shift(1) para excluir la barra actual)
    min_p = max(3, vol_window // 3)

    def _rolling_median_shifted(s):
        return s.rolling(vol_window, min_periods=min_p).median().shift(1)

    vol_median_hour = df.groupby(hour)["volume"].transform(_rolling_median_shifted)

    vol_threshold = vol_median_hour * vol_mult

    is_entry_hour = pd.Series(hour == (H_in % 24), index=df.index)
    is_exit_hour = pd.Series(hour == (H_out % 24), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["ret_K"] = ret_K
    out["vol_median_hour"] = vol_median_hour
    out["vol_threshold"] = vol_threshold
    out["is_entry_hour"] = is_entry_hour.astype(float)
    out["is_exit_hour"] = is_exit_hour.astype(float)

    return out


def generate_signals(df, H_in, H_out, K, vol_window, vol_mult):
    ind = indicators(df, H_in, H_out, K, vol_window, vol_mult)

    flat_or_negative = ind["ret_K"] <= 0
    thin_liquidity = df["volume"] < ind["vol_threshold"]

    entries = (
        (ind["is_entry_hour"] > 0.5)
        & flat_or_negative
        & thin_liquidity
    ).fillna(False).astype(bool)

    exits = (ind["is_exit_hour"] > 0.5).fillna(False).astype(bool)

    return entries, exits