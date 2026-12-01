"""Tests del contrato del código generado por el Coder.

El código lo escribe un LLM, así que llegará con errores de todo tipo: sintaxis
rota, funciones que faltan, parámetros que no coinciden, señales que nunca
disparan. Cada uno debe detectarse **antes** de gastar 25 ensayos de
optimización sobre código muerto.
"""

import numpy as np
import pandas as pd
import pytest

from team_agent.agents.code_contract import (
    compile_strategy,
    smoke_test,
    validate_code,
)

CODIGO_VALIDO = '''
import pandas as pd

PARAM_SPACE = {"periodo": (5, 30, "int"), "umbral": (15, 45, "int")}


def indicators(df, periodo, umbral):
    media = df["close"].rolling(periodo).mean()
    return pd.DataFrame({"media": media, "distancia": df["close"] - media})


def generate_signals(df, periodo, umbral):
    ind = indicators(df, periodo, umbral)
    entradas = (ind["distancia"] < -umbral / 100).fillna(False)
    salidas = (ind["distancia"] > 0).fillna(False)
    return entradas, salidas
'''

CODIGO_CON_STOP = CODIGO_VALIDO.replace(
    'PARAM_SPACE = {"periodo": (5, 30, "int"), "umbral": (15, 45, "int")}',
    'STOP_SPACE = {"stop_atr": (1.0, 3.0, "float")}\n'
    'PARAM_SPACE = {"periodo": (5, 30, "int"), "umbral": (15, 45, "int")}',
)


@pytest.fixture
def ohlcv():
    n = 500
    rng = np.random.default_rng(3)
    close = pd.Series(100 + np.cumsum(rng.normal(0, 1, n)))
    idx = pd.date_range("2024-01-01", periods=n, freq="1h")
    return pd.DataFrame(
        {"open": close.shift(1).fillna(100).to_numpy(), "high": (close + 1).to_numpy(),
         "low": (close - 1).to_numpy(), "close": close.to_numpy(), "volume": np.ones(n)},
        index=idx,
    )


class TestCodigoValido:
    def test_pasa_la_validacion(self):
        assert validate_code(CODIGO_VALIDO).ok

    def test_compila_y_expone_el_contrato(self):
        m = compile_strategy(CODIGO_VALIDO)
        assert set(m.param_space) == {"periodo", "umbral"}
        assert callable(m.generate_signals)
        assert callable(m.indicators)

    def test_pasa_el_smoke_test(self, ohlcv):
        m = compile_strategy(CODIGO_VALIDO)
        assert smoke_test(m, ohlcv, {"periodo": 10, "umbral": 20}) == []


class TestSeguridad:
    """Mitigación, no sandbox: rechaza lo que un modelo podría generar por
    accidente y las construcciones que permitirían evadir la comprobación."""

    @pytest.mark.parametrize(
        "fragmento",
        [
            "import os",
            "import subprocess",
            "from pathlib import Path",
            "import requests",
        ],
    )
    def test_rechaza_importaciones_fuera_de_la_lista(self, fragmento):
        r = validate_code(fragmento + "\n" + CODIGO_VALIDO)
        assert not r.ok
        assert any("importación no permitida" in p for p in r.problems)

    @pytest.mark.parametrize("nombre", ["exec", "eval", "open", "__import__", "compile"])
    def test_rechaza_construcciones_peligrosas(self, nombre):
        codigo = CODIGO_VALIDO + f"\n_ = {nombre}\n"
        r = validate_code(codigo)
        assert not r.ok
        assert any(nombre in p for p in r.problems)

    def test_rechaza_atributos_internos(self):
        """`().__class__.__bases__` es la vía clásica para alcanzar el intérprete."""
        r = validate_code(CODIGO_VALIDO + "\n_ = ().__class__\n")
        assert not r.ok
        assert any("atributo interno" in p for p in r.problems)

    def test_permite_las_importaciones_necesarias(self):
        assert validate_code("import numpy as np\n" + CODIGO_VALIDO).ok

    def test_no_ejecuta_nada_durante_la_validacion(self, tmp_path):
        """La validación mira el árbol sintáctico; si ejecutara, este archivo
        aparecería."""
        rastro = tmp_path / "ejecutado.txt"
        codigo = f"import pathlib\npathlib.Path({str(rastro)!r}).write_text('x')\n"
        validate_code(codigo)
        assert not rastro.exists()


class TestContratoIncompleto:
    def test_detecta_sintaxis_rota(self):
        r = validate_code("def generate_signals(df:\n  pass")
        assert not r.ok
        assert any("sintaxis" in p for p in r.problems)

    def test_exige_generate_signals(self):
        r = validate_code("PARAM_SPACE = {}\ndef indicators(df):\n    return df\n")
        assert any("generate_signals" in p for p in r.problems)

    def test_exige_indicators(self):
        """decisions/0015: sin los indicadores intermedios, un umbral booleano
        puede ocultar un lookahead."""
        r = validate_code("PARAM_SPACE = {}\ndef generate_signals(df):\n    return df, df\n")
        assert any("indicators" in p for p in r.problems)

    def test_exige_param_space(self):
        codigo = CODIGO_VALIDO.replace('PARAM_SPACE = {"periodo": (5, 30, "int"), "umbral": (15, 45, "int")}', "")
        r = validate_code(codigo)
        assert any("PARAM_SPACE" in p for p in r.problems)

    def test_reporta_todos_los_problemas_de_una_vez(self):
        """Para que el Coder los corrija en un solo reintento."""
        r = validate_code("import os\n_ = eval\n")
        assert len(r.problems) >= 3


class TestParamSpaceMalFormado:
    def _compilar(self, param_space: str):
        codigo = CODIGO_VALIDO.replace(
            'PARAM_SPACE = {"periodo": (5, 30, "int"), "umbral": (15, 45, "int")}',
            f"PARAM_SPACE = {param_space}",
        )
        return compile_strategy(codigo)

    def test_rechaza_limites_invertidos(self):
        with pytest.raises(ValueError, match="no es menor que"):
            self._compilar('{"periodo": (30, 5, "int"), "umbral": (15, 45, "int")}')

    def test_rechaza_tipo_no_soportado(self):
        with pytest.raises(ValueError, match="no soportado"):
            self._compilar('{"periodo": (5, 30, "categorico"), "umbral": (15, 45, "int")}')

    def test_rechaza_espacio_vacio(self):
        with pytest.raises(ValueError, match="vacío"):
            self._compilar("{}")

    def test_rechaza_parametros_que_la_funcion_no_acepta(self):
        """El Optimizer sugeriría valores que nadie usa."""
        with pytest.raises(ValueError, match="declara"):
            self._compilar('{"periodo": (5, 30, "int"), "inventado": (1, 2, "int")}')

    def test_rechaza_mas_de_cinco_parametros(self):
        """El prompt del Coder pide máximo 5 (decisions/0019).

        Antes de este chequeo, un PARAM_SPACE de 6 pasaba el contrato entero y
        recién reventaba al llegar al Optimizer con un ValueError sin
        capturar: la idea se perdía como "error no controlado" -- excluida
        del análisis del embudo -- en vez de contar como el fallo del Coder
        que en realidad es (decisions/0099).
        """
        seis = ", ".join(f'"p{i}": (1, 10, "int")' for i in range(6))
        with pytest.raises(ValueError, match="6 parámetros.*máximo es 5"):
            self._compilar("{" + seis + "}")


class TestSmokeTest:
    def test_detecta_una_señal_que_nunca_dispara(self, ohlcv):
        """Causa número uno de estrategias muertas: condiciones contradictorias."""
        codigo = CODIGO_VALIDO.replace(
            'entradas = (ind["distancia"] < -umbral / 100).fillna(False)',
            'entradas = (df["close"] < -1e9)',
        )
        m = compile_strategy(codigo)
        problemas = smoke_test(m, ohlcv, {"periodo": 10, "umbral": 20})
        assert any("no dispara nunca" in p for p in problemas)

    def test_detecta_series_desalineadas(self, ohlcv):
        codigo = CODIGO_VALIDO.replace(
            "return entradas, salidas", "return entradas.iloc[:-5], salidas"
        )
        m = compile_strategy(codigo)
        problemas = smoke_test(m, ohlcv, {"periodo": 10, "umbral": 20})
        assert any("valores para" in p for p in problemas)

    def test_detecta_señales_no_booleanas(self, ohlcv):
        codigo = CODIGO_VALIDO.replace(
            "return entradas, salidas", "return entradas.astype(float), salidas"
        )
        m = compile_strategy(codigo)
        problemas = smoke_test(m, ohlcv, {"periodo": 10, "umbral": 20})
        assert any("booleanos" in p for p in problemas)

    def test_captura_una_excepcion_en_tiempo_de_ejecucion(self, ohlcv):
        codigo = CODIGO_VALIDO.replace(
            'ind = indicators(df, periodo, umbral)', 'ind = indicators(df, periodo, umbral) / 0.0\n    raise RuntimeError("boom")'
        )
        m = compile_strategy(codigo)
        problemas = smoke_test(m, ohlcv, {"periodo": 10, "umbral": 20})
        assert any("falló" in p for p in problemas)


class TestStopSpace:
    def test_lo_expone_cuando_esta_declarado(self):
        m = compile_strategy(CODIGO_CON_STOP)
        assert m.stop_space == {"stop_atr": (1.0, 3.0, "float")}

    def test_es_none_cuando_no_esta(self):
        """El brazo por defecto no declara stop: no es un error."""
        assert compile_strategy(CODIGO_VALIDO).stop_space is None

    def test_stop_atr_NO_va_en_param_space(self):
        """generate_signals solo devuelve booleanos, así que un stop_atr en
        PARAM_SPACE sería un parámetro muerto y param_liveness lo mataría
        (decisions/0033)."""
        m = compile_strategy(CODIGO_CON_STOP)
        assert "stop_atr" not in m.param_space

    def test_rechaza_un_tope_por_encima_del_maximo(self):
        codigo = CODIGO_CON_STOP.replace('(1.0, 3.0, "float")', '(1.0, 8.0, "float")')
        with pytest.raises(ValueError, match="8.*máximo permitido.*3"):
            compile_strategy(codigo)

    def test_exige_el_stop_cuando_el_brazo_lo_pide(self):
        with pytest.raises(ValueError, match="STOP_SPACE"):
            compile_strategy(CODIGO_VALIDO, exige_stop=True)

    def test_no_lo_exige_por_defecto(self):
        compile_strategy(CODIGO_VALIDO)  # no levanta

    def test_rechaza_una_clave_que_no_sea_stop_atr(self):
        codigo = CODIGO_CON_STOP.replace('"stop_atr"', '"stop_pct"')
        with pytest.raises(ValueError, match="stop_atr"):
            compile_strategy(codigo)

    def test_stop_atr_no_puede_ser_un_parametro_de_señal_en_el_brazo(self):
        """Dentro del brazo `declarado`, `stop_atr` es del MOTOR. Si
        `PARAM_SPACE` también lo usara, `run_optimizer` arma su espacio de
        búsqueda como `{**param_space, **stop_space}` y esa unión pisaría en
        silencio el rango que el Coder puso a propósito para su parámetro de
        señal. El prompt de ese brazo anuncia el nombre reservado, así que el
        rechazo es legible para el modelo."""
        codigo = CODIGO_CON_STOP.replace("periodo", "stop_atr")
        with pytest.raises(ValueError, match="reservado"):
            compile_strategy(codigo, exige_stop=True)

    def test_stop_atr_SI_es_un_parametro_de_señal_valido_fuera_del_brazo(self):
        """12 de las 105 estrategias aprobadas declaran `stop_atr` en su
        `PARAM_SPACE` como parámetro de señal. Reservar el nombre fuera del
        brazo las dejaba sin poder recompilar —rompiendo `verificar_mt5.py`,
        `recalcular_referencia.py` y los notebooks— y cambiaba el contrato del
        brazo de referencia contra el que ya se corrieron 109 sesiones. Sin
        `STOP_SPACE` no hay colisión posible."""
        codigo = CODIGO_VALIDO.replace("periodo", "stop_atr")
        m = compile_strategy(codigo)
        assert "stop_atr" in m.param_space
        assert m.stop_space is None


class TestCoberturaDeHints:
    """La idea propone una grilla; el código tiene que poder alcanzarla
    (decisions/0145). Cobertura, no igualdad: exigir los extremos exactos
    empujaría el óptimo al borde y dispararía el veto de decisions/0044."""

    def test_un_rango_disjunto_se_rechaza(self):
        from team_agent.agents.code_contract import param_space_cubre_hints

        problemas = param_space_cubre_hints(
            {"n": (5, 30, "int")}, {"n": [72, 120, 200]})
        assert len(problemas) == 1
        assert "'n'" in problemas[0] and "no cubre" in problemas[0]

    def test_un_rango_que_cubre_pasa(self):
        from team_agent.agents.code_contract import param_space_cubre_hints

        assert param_space_cubre_hints(
            {"n": (50, 250, "int")}, {"n": [72, 120, 200]}) == []

    def test_ampliar_vale_y_estrechar_no(self):
        from team_agent.agents.code_contract import param_space_cubre_hints

        assert param_space_cubre_hints({"n": (1, 999, "int")}, {"n": [72, 200]}) == []
        assert param_space_cubre_hints({"n": (72, 150, "int")}, {"n": [72, 200]})

    def test_un_hint_sin_parametro_del_mismo_nombre_se_rechaza(self):
        from team_agent.agents.code_contract import param_space_cubre_hints

        problemas = param_space_cubre_hints(
            {"periodo": (5, 30, "int")}, {"n_tend": [72, 200]})
        assert len(problemas) == 1
        assert "'n_tend'" in problemas[0]
        assert "mismo nombre" in problemas[0]

    def test_los_hints_no_numericos_se_ignoran(self):
        from team_agent.agents.code_contract import param_space_cubre_hints

        assert param_space_cubre_hints(
            {"n": (5, 30, "int")},
            {"nota": "usar una media exponencial", "modo": ["rapido", "lento"]}) == []

    def test_sin_hints_no_exige_nada(self):
        from team_agent.agents.code_contract import param_space_cubre_hints

        assert param_space_cubre_hints({"n": (5, 30, "int")}, None) == []
        assert param_space_cubre_hints({"n": (5, 30, "int")}, {}) == []

    def test_un_dict_min_max_se_entiende(self):
        from team_agent.agents.code_contract import rangos_de_hints

        assert rangos_de_hints({"n": {"min": 10, "max": 40}}) == {"n": (10.0, 40.0)}

    def test_un_escalar_se_ignora(self):
        """Un número suelto es una constante, no una grilla libre: no hay
        nada que PARAM_SPACE tenga que cubrir (ruling H11)."""
        from team_agent.agents.code_contract import rangos_de_hints

        assert rangos_de_hints({"z": 2.5}) == {}

    def test_el_hint_stop_atr_se_ignora(self):
        """El stop lo busca el optimizador aparte (STOP_SPACE); PARAM_SPACE
        nunca lo declara y por lo tanto nunca puede cubrirlo (ruling H11)."""
        from team_agent.agents.code_contract import (
            param_space_cubre_hints, rangos_de_hints)

        assert rangos_de_hints({"stop_atr": [1.0, 2.0, 5.0]}) == {}
        assert param_space_cubre_hints({}, {"stop_atr": [1.0, 2.0, 5.0]}) == []

    def test_un_hint_vacio_no_produce_rango(self):
        from team_agent.agents.code_contract import rangos_de_hints

        assert rangos_de_hints({"n": [], "m": {}, "s": None}) == {}


class TestCoberturaDeHintsLimites:
    """T8-1 y T8-3 (revisión final)."""

    def test_un_nan_en_la_lista_no_anula_la_comprobacion(self):
        from team_agent.agents.code_contract import param_space_cubre_hints

        assert param_space_cubre_hints(
            {"n": (10, 40, "int")}, {"n": [float("nan"), 5, 100]})

    def test_los_no_finitos_se_filtran(self):
        from team_agent.agents.code_contract import rangos_de_hints

        nan, inf = float("nan"), float("inf")
        assert rangos_de_hints({"n": [10, nan, 40, inf, -inf]}) == {"n": (10.0, 40.0)}
        assert rangos_de_hints({"n": [nan, inf]}) == {}
        assert rangos_de_hints({"n": {"min": nan, "max": 40}}) == {}
        assert rangos_de_hints({"n": {"min": 10, "max": inf}}) == {}

    def test_mas_hints_que_el_maximo_de_parametros_no_se_exigen(self, caplog):
        """Exigir más parámetros de los que el contrato admite es imposible de
        cumplir: solo quemaría los reintentos del Coder."""
        import logging

        from team_agent.agents.code_contract import param_space_cubre_hints
        from team_agent.config.settings import OPTIMIZER_CONFIG

        n = OPTIMIZER_CONFIG["max_params"] + 1
        hints = {f"p{i}": [1, 2] for i in range(n)}
        with caplog.at_level(logging.WARNING):
            assert param_space_cubre_hints({"p0": (5, 9, "int")}, hints) == []
        avisos = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(avisos) == 1
        assert str(n) in avisos[0].getMessage()

    def test_en_el_maximo_justo_se_sigue_exigiendo(self):
        from team_agent.agents.code_contract import param_space_cubre_hints
        from team_agent.config.settings import OPTIMIZER_CONFIG

        n = OPTIMIZER_CONFIG["max_params"]
        hints = {f"p{i}": [1, 2] for i in range(n)}
        assert param_space_cubre_hints({}, hints)

    def test_los_escalares_y_stop_atr_no_cuentan_para_el_maximo(self):
        from team_agent.agents.code_contract import param_space_cubre_hints
        from team_agent.config.settings import OPTIMIZER_CONFIG

        n = OPTIMIZER_CONFIG["max_params"]
        hints = {f"p{i}": [1, 2] for i in range(n)}
        hints.update({"c": 3.0, "stop_atr": [1.0, 2.0]})
        assert param_space_cubre_hints({}, hints)
