"""Tests for the attribute-aware prompt and coercion helpers in
``graph_extraction.py``."""

from __future__ import annotations

import pytest

from graphrag_sdk.core.models import (
    Entity,
    Ontology,
    Attribute,
    Relation,
)
from graphrag_sdk.ingestion.extraction_strategies.graph_extraction import (
    VERIFY_EXTRACT_RELS_PROMPT,
    _DEFAULT_JSON_EXAMPLE,
    _JSON_EXAMPLE_WITH_ATTRS,
    _coerce_attribute_value,
    _coerce_attributes,
    _render_attribute_block,
    _ontology_has_attributes,
)


# ── _render_attribute_block ──────────────────────────────


class TestRenderAttributeSchemaBlock:
    def test_empty_schema_renders_empty(self):
        assert _render_attribute_block(Ontology()) == ""

    def test_schema_with_no_attributes_renders_empty(self):
        s = Ontology(entities=[Entity(label="Person")])
        assert _render_attribute_block(s) == ""

    def test_includes_only_types_with_declared_properties(self):
        s = Ontology(
            entities=[
                Entity(
                    label="Person",
                    properties=[Attribute(name="age", type="INTEGER")],
                ),
                Entity(label="Company"),  # no properties; should not appear
            ],
        )
        block = _render_attribute_block(s)
        assert "Person" in block
        assert "age (INTEGER)" in block
        # Bare Company without a colon shouldn't appear; the only "Company"
        # in the rendered output would be as part of an entity bullet.
        assert "- Company:" not in block

    def test_renders_relation_attributes(self):
        s = Ontology(
            entities=[Entity(label="Person"), Entity(label="Company")],
            relations=[
                Relation(
                    label="WORKS_AT",
                    properties=[Attribute(name="since", type="DATE")],
                ),
            ],
        )
        block = _render_attribute_block(s)
        assert "Relation attributes" in block
        assert "WORKS_AT" in block
        assert "since (DATE)" in block


class TestStructuredAttributesStayWithTheirTable:
    """A property a table declared is that table's to write.

    ``TableMapping`` registers ``employees__age`` with ``structured=True``. The
    prose extractor must not be asked for it: nodes are upserted with
    ``SET n += props``, so a PDF stating an age would replace the CSV's value
    under the CSV's own name. Measured before this: the prompt listed
    ``employees__age (INTEGER) — age, from table employees`` under Person.
    """

    def _schema(self):
        return Ontology(
            entities=[
                Entity(
                    label="Person",
                    properties=[
                        Attribute(name="employees__age", type="INTEGER", structured=True),
                        Attribute(name="age", type="INTEGER"),
                    ],
                ),
            ],
            relations=[
                Relation(
                    label="WORKS_AT",
                    properties=[Attribute(name="employees__since", type="DATE", structured=True)],
                ),
            ],
        )

    def test_the_prompt_never_asks_for_a_table_owned_property(self):
        block = _render_attribute_block(self._schema())
        assert "employees__age" not in block
        assert "employees__since" not in block
        assert "age (INTEGER)" in block

    def test_a_schema_with_only_table_properties_is_property_less_to_the_extractor(self):
        s = Ontology(
            entities=[
                Entity(
                    label="Person",
                    properties=[Attribute(name="employees__age", type="INTEGER", structured=True)],
                )
            ]
        )
        assert _render_attribute_block(s) == ""
        assert _ontology_has_attributes(s) is False

    def test_a_model_that_answers_anyway_is_not_written(self):
        # Mirrors what the parser does with the schema: coerce only the
        # extractable declarations, so a stray structured key is dropped.
        from graphrag_sdk.ingestion.extraction_strategies.graph_extraction import _prose_extractable

        properties = self._schema().entities[0].properties
        declared = {p.name: p for p in properties if _prose_extractable(p)}
        out = _coerce_attributes({"employees__age": 35, "age": 35}, declared)
        assert out == {"age": 35}


class TestSchemaHasAttributes:
    def test_empty_schema(self):
        assert _ontology_has_attributes(Ontology()) is False

    def test_only_entity_attrs(self):
        s = Ontology(
            entities=[
                Entity(
                    label="Person",
                    properties=[Attribute(name="age", type="INTEGER")],
                )
            ]
        )
        assert _ontology_has_attributes(s) is True

    def test_only_relation_attrs(self):
        s = Ontology(
            relations=[
                Relation(
                    label="WORKS_AT",
                    properties=[Attribute(name="since", type="DATE")],
                )
            ]
        )
        assert _ontology_has_attributes(s) is True


# ── _coerce_attribute_value ──────────────────────────────────────


class TestCoerceAttributeValue:
    @pytest.mark.parametrize(
        "value,prop_type,expected",
        [
            ("56", "INTEGER", (True, 56)),
            (56.7, "INTEGER", (True, 56)),
            ("abc", "INTEGER", (False, None)),
            (None, "INTEGER", (False, None)),
            ("1867-11-07", "DATE", (True, "1867-11-07")),
            ("1867-11-07T12:00:00", "DATE", (True, "1867-11-07")),
            ("not a date", "DATE", (False, None)),
            ("yes", "BOOLEAN", (True, True)),
            ("False", "BOOLEAN", (True, False)),
            ("maybe", "BOOLEAN", (False, None)),
            (1, "BOOLEAN", (True, True)),
            (0, "BOOLEAN", (True, False)),
            (1.0, "BOOLEAN", (True, True)),
            (0.0, "BOOLEAN", (True, False)),
            (2, "BOOLEAN", (False, None)),
            (-1, "BOOLEAN", (False, None)),
            (0.5, "BOOLEAN", (False, None)),
            (float("nan"), "BOOLEAN", (False, None)),
            ("hello", "STRING", (True, "hello")),
            ("  ", "STRING", (False, None)),
            (42, "STRING", (True, "42")),
            (["a", "b"], "LIST", (True, ["a", "b"])),
            ("solo", "LIST", (True, ["solo"])),
            ({"bad": True}, "LIST", (False, None)),
        ],
    )
    def test_matrix(self, value, prop_type, expected):
        assert _coerce_attribute_value(value, prop_type) == expected


class TestNonFiniteNumbersAreDropped:
    """#421: an INTEGER of "infinity" or "1e999" raised OverflowError and failed
    the ingest. #436: a FLOAT of "NaN" was stored as NaN."""

    @pytest.mark.parametrize(
        "value", ["infinity", "-inf", "1e999", float("inf"), "nan", float("nan")]
    )
    def test_integer(self, value):
        assert _coerce_attribute_value(value, "INTEGER") == (False, None)

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            (9007199254740993, 9007199254740993),
            ("9007199254740993", 9007199254740993),
            (" -9007199254740993 ", -9007199254740993),
            (2**63 - 1, 2**63 - 1),
            (str(-(2**63)), -(2**63)),
            ("30.0", 30),
            (30.7, 30),
        ],
    )
    def test_integer_keeps_its_exact_value(self, value, expected):
        assert _coerce_attribute_value(value, "INTEGER") == (True, expected)

    @pytest.mark.parametrize("value", [2**63, str(-(2**63) - 1), 10**400, "1" * 5000, 1e30])
    def test_integer_falkordb_cannot_store_is_dropped(self, value):
        assert _coerce_attribute_value(value, "INTEGER") == (False, None)

    @pytest.mark.parametrize(
        "value", ["NaN", "nan", "inf", "-Infinity", "1e999", float("nan"), float("inf")]
    )
    def test_float(self, value):
        assert _coerce_attribute_value(value, "FLOAT") == (False, None)

    @pytest.mark.parametrize("prop_type", ["INTEGER", "FLOAT"])
    def test_python_int_too_large_for_a_float(self, prop_type):
        """float(10**400) raises OverflowError itself (no infinity is produced),
        so this reaches the OverflowError handler directly."""
        assert _coerce_attribute_value(10**400, prop_type) == (False, None)

    def test_finite_numbers_still_coerce(self):
        assert _coerce_attribute_value("1.5", "FLOAT") == (True, 1.5)
        assert _coerce_attribute_value("1e3", "INTEGER") == (True, 1000)

    def test_the_rest_of_the_entity_is_kept(self):
        declared = {
            "age": Attribute(name="age", type="INTEGER"),
            "height": Attribute(name="height", type="FLOAT"),
            "nickname": Attribute(name="nickname", type="STRING"),
        }
        raw = {"age": "infinity", "height": "NaN", "nickname": "Al"}
        assert _coerce_attributes(raw, declared) == {
            "age": None,
            "height": None,
            "nickname": "Al",
        }


class TestCoerceAttributes:
    def test_every_declared_property_appears_in_result(self):
        """Result shape is uniform: every declared key is present, with the
        coerced value or None. Never drop the enclosing record."""
        declared = {
            "age": Attribute(name="age", type="INTEGER"),
            "birth_date": Attribute(name="birth_date", type="DATE"),
            "nickname": Attribute(name="nickname", type="STRING"),
        }
        result = _coerce_attributes({"age": "56", "birth_date": "1867-11-07"}, declared)
        assert result == {"age": 56, "birth_date": "1867-11-07", "nickname": None}

    def test_uncoercible_value_becomes_none(self):
        declared = {"age": Attribute(name="age", type="INTEGER")}
        assert _coerce_attributes({"age": "abc"}, declared) == {"age": None}

    def test_undeclared_keys_are_ignored(self):
        declared = {"age": Attribute(name="age", type="INTEGER")}
        result = _coerce_attributes({"age": 56, "unknown": "x"}, declared)
        assert result == {"age": 56}


# ── prompt template integration ──────────────────────────────────


class TestPromptTemplate:
    def test_property_less_schema_keeps_block_empty(self):
        s = Ontology(entities=[Entity(label="Person")])
        prompt = VERIFY_EXTRACT_RELS_PROMPT.format(
            entity_types="Person",
            relation_patterns="",
            attribute_block=_render_attribute_block(s),
            relationship_type_instruction="- type: ...\n",
            entities_json="[]",
            text="...",
            json_example=_DEFAULT_JSON_EXAMPLE,
        )
        # No attribute-extraction section should appear.
        assert "## Attribute extraction" not in prompt
        # Original entity-shape example must be intact.
        assert '"description": "..."' in prompt

    def test_schema_with_attributes_injects_section_and_example(self):
        s = Ontology(
            entities=[
                Entity(
                    label="Person",
                    properties=[Attribute(name="age", type="INTEGER")],
                ),
            ]
        )
        prompt = VERIFY_EXTRACT_RELS_PROMPT.format(
            entity_types="Person",
            relation_patterns="",
            attribute_block=_render_attribute_block(s),
            relationship_type_instruction="- type: ...\n",
            entities_json="[]",
            text="...",
            json_example=_JSON_EXAMPLE_WITH_ATTRS,
        )
        assert "## Attribute extraction" in prompt
        assert "age (INTEGER)" in prompt
        # The example output ontology must mention attributes so the LLM
        # knows to include the field.
        assert '"attributes"' in prompt

    def test_json_examples_are_valid_json_in_rendered_prompt(self):
        import json

        for example in (_DEFAULT_JSON_EXAMPLE, _JSON_EXAMPLE_WITH_ATTRS):
            prompt = VERIFY_EXTRACT_RELS_PROMPT.format(
                entity_types="Person",
                relation_patterns="",
                attribute_block="",
                relationship_type_instruction="- type: ...\n",
                entities_json="[]",
                text="...",
                json_example=example,
            )
            assert "{{" not in prompt
            assert example in prompt
            json.loads(example)
