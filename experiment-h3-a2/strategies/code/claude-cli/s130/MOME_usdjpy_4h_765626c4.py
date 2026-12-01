import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_mom": (10, 80, "int"),
    "n_ma": (10, 100, "int"),
    "umbral_mom": (0.3, 2.5, "float"),
    "umbral_salida": (-0.5, 0.5, "float"),
}


def indicators(df, n_mom, n_ma, umbral_mom, umbral_salida):
    close = df["close"]

    # Retorno logarítmico barra a barra (usa solo información hasta la barra actual)
    log_ret = np.log(close / close.shift(1))

    # Retorno acumulado en las últimas n_mom barras, sin remuestreo
    cum_log_ret = np.log(close / close.shift(n_mom))

    # Volatilidad de los retornos por barra sobre la misma ventana
    vol_ret = log_ret.rolling(window=n_mom, min_periods=n_mom).std()
    vol_ret = vol_ret.replace(0.0, np.nan)  # evita división por cero / señales infinitas

    # Momentum normalizado por volatilidad (unidades tipo z-score)
    momentum_norm = cum_log_ret / (vol_ret * np.sqrt(n_mom))

    # Media móvil de tendencia como filtro/gatillo de salida
    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "cum_log_ret": cum_log_ret,
            "vol_ret": vol_ret,
            "momentum_norm": momentum_norm,
            "ma": ma,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_mom, n_ma, umbral_mom, umbral_salida):
    ind = indicators(df, n_mom, n_ma, umbral_mom, umbral_salida)
    close = df["close"]
    momentum_norm = ind["momentum_norm"]
    ma = ind["ma"]

    valid = momentum_norm.notna() & ma.notna()

    entries = valid & (momentum_norm > umbral_mom) & (close > ma)
    exits = valid & ((momentum_norm < umbral_salida) | (close < ma))

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits