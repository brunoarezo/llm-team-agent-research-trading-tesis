"""El eje de stop loss: qué modos existen y cuáles se pueden correr."""
import pytest

from team_agent.config import stops


class TestModos:
    def test_el_defecto_es_sin_stop(self):
        """Las 109 sesiones con datos ya corridas son la condición de referencia."""
        assert stops.MODO_POR_DEFECTO == "sin_stop"

    def test_estan_los_cuatro_modos(self):
        assert set(stops.MODOS) == {
            "sin_stop", "declarado", "uniforme", "declarado_opcional"}

    def test_uniforme_esta_declarado_pero_no_es_ejecutable(self):
        """Dejarlo elegible daría corridas que se creen de un brazo y son de otro."""
        assert "uniforme" in stops.MODOS
        assert "uniforme" not in stops.MODOS_EJECUTABLES


class TestValidar:
    def test_acepta_los_ejecutables(self):
        assert stops.validar("sin_stop") == "sin_stop"
        assert stops.validar("declarado") == "declarado"

    def test_rechaza_un_modo_inventado(self):
        with pytest.raises(ValueError, match="desconocido"):
            stops.validar("con_trailing")

    def test_rechaza_el_declarado_sin_implementar(self):
        with pytest.raises(NotImplementedError, match="uniforme"):
            stops.validar("uniforme")


class TestPideStop:
    def test_solo_el_brazo_declarado_pide_stop(self):
        assert stops.pide_stop("declarado") is True
        assert stops.pide_stop("sin_stop") is False


class TestModoOpcional:
    def test_es_ejecutable(self):
        assert "declarado_opcional" in stops.MODOS_EJECUTABLES
        assert stops.validar("declarado_opcional") == "declarado_opcional"

    def test_exige_declarar_el_espacio_igual_que_declarado(self):
        """La estrategia declara el rango; quien decide usarlo es el optimizador."""
        assert stops.pide_stop("declarado_opcional") is True

    def test_solo_el_opcional_deja_elegir(self):
        assert stops.stop_opcional("declarado_opcional") is True
        assert stops.stop_opcional("declarado") is False
        assert stops.stop_opcional("sin_stop") is False
