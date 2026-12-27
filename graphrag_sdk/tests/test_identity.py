"""Near-miss identity: finding the pairs exact matching cannot, and acting on them.

The join between a table row and a prose mention is the canonical name. Real
sources disagree about spelling in ways it cannot unify, so the interesting
failure is not a wrong merge — it is two nodes that should have been one, with
no warning.
"""

from __future__ import annotations

import logging

import pytest

from graphrag_sdk import Column, Entity, ExactMatchResolution, Ontology, TableMapping
from graphrag_sdk.storage.deduplicator import EntityDeduplicator, _survivor_rank
from graphrag_sdk.storage.identity import canonical_key, find_near_misses, why_same

from .dedup_sim import AllDifferentJudge

# The mapping is part of the ontology now, declared once and found by ``ingest``
# on the file's basename — so the file each test writes must be named for it.
_HR = TableMapping(
    source="hr.csv",
    label="Person",
    key="employee_id",
    name="full_name",
    properties={"age": Column("age", "INTEGER")},
)
_ORGS = TableMapping(
    source="orgs.csv",
    label="Organization",
    key="org_id",
    name="org_name",
    properties={"employee_count": Column("employee_count", "INTEGER")},
)


@pytest.fixture
def resolver():
    return ExactMatchResolution(resolve_property="name")


class TestTheRules:
    """Tuned for recall: a missed pair is a silent wrong answer, a surfaced one
    costs a reader a line to dismiss. Nothing here merges, so that trade is free.
    """

    @pytest.mark.parametrize(
        ("a", "b"),
        [
            ("Maya Ellison", "M. Ellison"),
            ("Tomas Reyes", "T. Reyes"),
            ("J. R. R. Tolkien", "John Ronald Reuel Tolkien"),
            ("M. J. Ellison", "Maya Ellison"),
            ("M. Jane Ellison", "Maya Jane Ellison"),
            # One middle name the full form leaves out is still a short form.
            ("M. Jane Ellison", "Maya Ellison"),
            ("F. Scott Fitzgerald", "Francis Fitzgerald"),
            ("Northwind Energy", "Northwind Energy AS"),
            ("Kestrel Grid", "Kestrel Grid Ltd."),
            ("Globex Ltd", "Globex Limited"),
            ("Acme Corporation", "Acme Corp"),
            ("Jean-Luc Picard", "Jean Luc Picard"),
            ("Priya Raman", "Raman, Priya"),
        ],
    )
    def test_pairs_that_must_be_surfaced(self, a, b):
        assert why_same(a, b), f"{a!r} ~ {b!r} would have been missed"
        assert why_same(b, a), "the rule must not depend on argument order"

    @pytest.mark.parametrize(
        ("a", "b"),
        [
            ("Maya Ellison", "Maya Ellis"),
            ("John Smith", "Jane Smith"),
            ("Northwind Energy", "Southwind Energy"),
            ("Acme Corporation", "Acme Industries"),
            ("Tomas Reyes", "Tomas Reyna"),
            ("Kestrel Grid", "Kestrel Power"),
            ("Priya Raman", "Priya Ramesh"),
            ("Bank of Norway", "Bank of Sweden"),
            ("Maya Ellison", "Ellison"),
            ("Model 1.5", "Model 15"),
            ("1.12.2020", "11.2.2020"),
            # "1" is a prefix of "10" and "11", but a digit is no one's initial.
            ("11 January 2013", "1 January 2013"),
            ("10 September 1950", "1 November 1950"),
            # A short form drops given names or cuts them to initials; it does
            # not gain more than one word the long form lacks.
            ("C. K. Schoonmaker Stone House", "Custom House"),
        ],
    )
    def test_pairs_that_must_not_be(self, a, b):
        assert why_same(a, b) is None, f"{a!r} ~ {b!r} was wrongly surfaced"
        assert why_same(b, a) is None, "the rule must not depend on argument order"

    @pytest.mark.parametrize(
        ("a", "b"),
        [("J Records", "Jive Records"), ("I-League", "Indonesia Super League")],
    )
    def test_no_initial_under_a_label_that_names_no_person(self, a, b):
        """The name alone looks like "J Smith" / "John Smith"; the label says
        it is a record label or a football league, where a letter is no one's
        initial."""
        assert why_same(a, b, label="Organization") is None
        assert why_same(a, b, label="Person")

    @pytest.mark.parametrize("label", ["Person", "Employee", "Author", "Unknown", None])
    def test_the_initial_rule_keeps_every_label_that_may_hold_people(self, label):
        """Not Person only: the SDK cannot know that a custom label holds no
        people, and the HR table this feature exists for may well say
        "Employee"."""
        reason = why_same("Maya Ellison", "M. Ellison", label=label)
        assert reason == "the same surname, with one given name written as an initial"

    def test_the_labels_without_people_are_the_default_types_but_person(self):
        """A new default type must be decided on here, not missed."""
        from graphrag_sdk.ingestion.extraction_strategies.entity_extractors import (
            DEFAULT_ENTITY_TYPES,
        )
        from graphrag_sdk.storage.identity import _NEVER_A_PERSON

        assert _NEVER_A_PERSON == {t.casefold() for t in DEFAULT_ENTITY_TYPES} - {"person"}

    def test_the_report_passes_each_entity_label_to_the_rule(self, monkeypatch):
        """The result alone cannot show it: blocking already keeps the
        Organization and Date pairs apart, and the Person pair is reported with
        or without a label. So a spy checks that the label reaches the rule."""
        from graphrag_sdk.storage import identity

        original = identity.why_same
        calls: list[tuple[set[str], str | None]] = []

        def spy(name_a, name_b, *, label=None):
            calls.append(({name_a, name_b}, label))
            return original(name_a, name_b, label=label)

        monkeypatch.setattr(identity, "why_same", spy)
        found = find_near_misses(
            [
                {"id": "a", "name": "J Records", "label": "Organization", "is_stub": None},
                {"id": "b", "name": "Jive Records", "label": "Organization", "is_stub": None},
                {"id": "c", "name": "1 November 1950", "label": "Date", "is_stub": None},
                {"id": "d", "name": "10 November 1950", "label": "Date", "is_stub": None},
                {"id": "e", "name": "Maya Ellison", "label": "Person", "is_stub": None},
                {"id": "f", "name": "M. Ellison", "label": "Person", "is_stub": None},
            ]
        )
        assert [(m.label, {m.name_a, m.name_b}) for m in found] == [
            ("Person", {"Maya Ellison", "M. Ellison"})
        ]
        assert calls == [({"Maya Ellison", "M. Ellison"}, "Person")]

    def test_an_exact_match_is_not_a_near_miss(self):
        """Exact matching already merged it; reporting it again is noise."""
        assert why_same("Maya Ellison", "maya ellison") is None

    def test_a_legal_form_is_not_stripped_to_nothing(self):
        """'Group' is noise in 'Kestrel Group' and the whole name in 'Group'."""
        assert why_same("Group", "Holdings") is None

    def test_a_row_meeting_prose_is_ranked_first(self):
        """That pair is what this feature exists for, so it leads the report."""
        found = find_near_misses(
            [
                {"id": "a", "name": "Kestrel Grid", "label": "Organization", "is_stub": None},
                {"id": "b", "name": "Kestrel Grid Ltd", "label": "Organization", "is_stub": None},
                {"id": "e-1__person", "name": "Maya Ellison", "label": "Person", "is_stub": False},
                {"id": "m__person", "name": "M. Ellison", "label": "Person", "is_stub": None},
            ]
        )
        assert len(found) == 2
        assert found[0].bridges_a_declared_source
        assert found[0].label == "Person"

    def test_different_labels_are_not_compared(self):
        """Across labels is a different problem with its own report."""
        assert not find_near_misses(
            [
                {"id": "a", "name": "Acme Corp", "label": "Organization", "is_stub": None},
                {"id": "b", "name": "Acme Corporation", "label": "Product", "is_stub": None},
            ]
        )

    def test_involving_applies_limit_after_filtering_old_pairs(self):
        """50 old Organization pairs must not crowd out a new Person near-miss (#460)."""
        entities: list[dict] = []
        for i in range(55):
            entities.append(
                {
                    "id": f"org_a_{i}",
                    "name": f"Northwind {i} Energy",
                    "label": "Organization",
                    "is_stub": None,
                }
            )
            entities.append(
                {
                    "id": f"org_b_{i}",
                    "name": f"Northwind {i} Energy Ltd",
                    "label": "Organization",
                    "is_stub": None,
                }
            )
        entities.append({"id": "old_m", "name": "M. Ellison", "label": "Person", "is_stub": None})
        entities.append(
            {"id": "new_maya", "name": "Maya Ellison", "label": "Person", "is_stub": False}
        )

        found = find_near_misses(entities, involving={"new_maya"})
        assert len(found) == 1
        assert {found[0].id_a, found[0].id_b} == {"old_m", "new_maya"}
        assert found[0].label == "Person"

        assert find_near_misses(entities, involving=set()) == []

    def test_involving_skips_unrelated_old_blocks_before_pair_generation(self):
        """``_candidate_pairs`` skips old-only blocks and emits only pairs touching ``required``."""
        from graphrag_sdk.storage.identity import _candidate_pairs

        # 4,000 old entities sharing one blocking key under the same label as a pending entity
        # would generate ~8M old-vs-old pairs if filtered only after candidate generation.
        entities = [
            {"id": f"old_smith_{i}", "name": "John Smith", "label": "Person", "is_stub": None}
            for i in range(4_000)
        ]
        entities.extend(
            [
                {"id": "old_m", "name": "M. Ellison", "label": "Person", "is_stub": None},
                {"id": "new_maya", "name": "Maya Ellison", "label": "Person", "is_stub": False},
                {"id": "new_maya_2", "name": "Ellison, Maya", "label": "Person", "is_stub": None},
            ]
        )

        pairs = list(_candidate_pairs("Person", entities, required={"new_maya"}))
        pair_ids = {frozenset((left["id"], right["id"])) for left, right in pairs}
        assert len(pairs) == 2
        assert pair_ids == {
            frozenset(("old_m", "new_maya")),
            frozenset(("new_maya", "new_maya_2")),
        }

        found = find_near_misses(entities, involving={"new_maya"})
        assert len(found) == 2
        assert {frozenset((m.id_a, m.id_b)) for m in found} == pair_ids

    async def test_incremental_report_near_misses_does_not_drop_new_pair_behind_old_cap(self):
        """Incremental ``_report_near_misses`` caps relevant pairs, not discarded ones (#460)."""
        survivors: dict[str, dict] = {}
        for i in range(55):
            survivors[f"org_a_{i}"] = {
                "id": f"org_a_{i}",
                "name": f"Northwind {i} Energy",
                "label": "Organization",
                "is_stub": None,
            }
            survivors[f"org_b_{i}"] = {
                "id": f"org_b_{i}",
                "name": f"Northwind {i} Energy Ltd",
                "label": "Organization",
                "is_stub": None,
            }
        survivors["old_m"] = {
            "id": "old_m",
            "name": "M. Ellison",
            "label": "Person",
            "is_stub": None,
        }
        survivors["new_maya"] = {
            "id": "new_maya",
            "name": "Maya Ellison",
            "label": "Person",
            "is_stub": False,
        }

        dedup = EntityDeduplicator(graph_store=None, embedder=None)  # type: ignore[arg-type]
        dedup._dedup_all = False
        dedup._pending_ids = ["new_maya"]
        dedup._run_entity_ids = ["new_maya"]
        dedup._near_ids = list(survivors.keys())

        async def _fake_fetch(_ids, _batch_size):
            return survivors

        dedup._fetch_entities_by_ids = _fake_fetch  # type: ignore[method-assign]

        await dedup._report_near_misses(batch_size=100)

        assert len(dedup.near_misses) == 1
        assert {dedup.near_misses[0].id_a, dedup.near_misses[0].id_b} == {"old_m", "new_maya"}
        assert dedup.near_misses[0].label == "Person"


class TestTheScanIsBlockedNotQuadratic:
    """``find_near_misses`` compares only names that share a comparable form.

    The all-against-all scan took 12 s at 1k entities under one label and gave
    up at 5k with a warning; ``finalize()`` ran it twice. Blocking must find the
    same pairs, so the check here is against :func:`why_same` applied to every
    pair — on a set built to exercise all three grounds it accepts on.
    """

    @staticmethod
    def _entities() -> list[dict]:
        import itertools
        import random

        rng = random.Random(7)
        first = ["Maya", "Marta", "Tomas", "Tobias", "Priya", "Jean-Luc", "J.", "John"]
        last = ["Ellison", "Reyes", "Raman", "Picard", "Holm", "Nguyen", "Tolkien"]
        orgs = ["Northwind Energy", "Kestrel Grid", "Globex", "Acme", "Initech"]
        forms = ["", " AS", " Ltd", " Ltd.", " Corp", " Corporation", " Limited", " LLC"]
        names = set()
        for a, b in itertools.product(first, last):
            names.add(f"{a} {b}")
            names.add(f"{b}, {a}")
            names.add(f"{a[0]}. {b}")
        for org, form in itertools.product(orgs, forms):
            names.add(org + form)
        for n in range(400):
            names.add(f"{rng.choice(first)} {rng.choice(last)} {n}")
        return [
            {"id": f"e{i}", "name": name, "label": "Thing", "is_stub": i % 5 == 0}
            for i, name in enumerate(sorted(names))
        ]

    @pytest.mark.parametrize("label", ["Thing", "Organization"])
    def test_blocking_finds_every_pair_the_pairwise_scan_found(self, label):
        """Under a label that may hold people and under one that does not,
        where the initial rule and its blocking key are both off."""
        import itertools

        entities = [{**e, "label": label} for e in self._entities()]
        expected = {
            frozenset((a["id"], b["id"]))
            for a, b in itertools.combinations(entities, 2)
            if why_same(a["name"], b["name"], label=label) is not None
        }
        assert len(expected) > 100, "the set must exercise the rules, not skip them"
        by_name = {e["name"]: e["id"] for e in entities}
        found = {
            frozenset((by_name[m.name_a], by_name[m.name_b]))
            for m in find_near_misses(entities, limit=len(entities) ** 2)
        }
        assert found == expected

    def test_an_overfull_block_is_skipped_with_a_warning_not_a_crash(self, caplog):
        from graphrag_sdk.storage import identity

        entities = [
            {"id": f"e{i}", "name": "Smith", "label": "Person", "is_stub": False}
            for i in range(identity._MAX_PER_LABEL + 1)
        ]
        entities.append({"id": "x", "name": "Maya Ellison", "label": "Person", "is_stub": False})
        entities.append({"id": "y", "name": "M. Ellison", "label": "Person", "is_stub": False})
        with caplog.at_level(logging.WARNING):
            found = find_near_misses(entities)
        assert [{m.name_a, m.name_b} for m in found] == [{"M. Ellison", "Maya Ellison"}]
        assert any("reduce to one comparable form (smith)" in m for m in caplog.messages)


class TestFinalizeReports:
    async def test_a_near_miss_with_an_entity_from_an_earlier_finalize_is_reported(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """ "M. Ellison" was finalized before the HR table arrived, so only the
        row is new. It is no exact match for the row, but it is among the row's
        nearest names, and that is enough to be reported."""
        rag = real_falkordb_rag_factory(
            llm=llm,
            resolver=resolver,
            ontology=Ontology(entities=[Entity(label="Person")], tables=[_HR]),
        )
        await rag.query(
            "CREATE (:__Entity__:Person {id:'m_ellison__person', name:'M. Ellison', "
            "description:'an engineer who led the remediation plan'})"
        )
        await rag.finalize(judge=AllDifferentJudge())
        path = tmp_path / "hr.csv"
        path.write_text("employee_id,full_name,age\nE-1,Maya Ellison,34\n")
        await rag.ingest(str(path))

        summary = await rag.finalize(judge=AllDifferentJudge())

        assert any(
            "Maya Ellison" in line and "M. Ellison" in line for line in summary.probable_duplicates
        ), summary.probable_duplicates
        await rag.close()

    async def test_a_near_miss_is_reported_and_not_merged(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path, caplog
    ):
        rag = real_falkordb_rag_factory(
            llm=llm,
            resolver=resolver,
            ontology=Ontology(entities=[Entity(label="Person")], tables=[_HR]),
        )
        # Written by hand without a vector: pending, as ingest leaves a new entity.
        await rag.query(
            "CREATE (:__Entity__:Person {id:'m_ellison__person', name:'M. Ellison', "
            "description:'an engineer who led the remediation plan'})"
        )
        path = tmp_path / "hr.csv"
        path.write_text("employee_id,full_name,age\nE-1,Maya Ellison,34\n")
        await rag.ingest(str(path))

        # Nothing judged the same: this is about what the name rule alone does.
        with caplog.at_level(logging.WARNING):
            summary = await rag.finalize(judge=AllDifferentJudge())

        assert any(
            "Maya Ellison" in line and "M. Ellison" in line for line in summary.probable_duplicates
        )
        assert any("did not merge" in message for message in caplog.messages)

        # Reported, not merged. Two nodes are recoverable; a merge is not, and
        # a merge would not even hold — the next extraction recreates the node
        # it deleted. The fix is the spelling in the source, or the judge.
        people = await rag.query("MATCH (p:Person) RETURN count(p)")
        assert people[0][0] == 2
        await rag.close()

    async def test_a_clean_graph_reports_nothing(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        rag = real_falkordb_rag_factory(
            llm=llm,
            resolver=resolver,
            ontology=Ontology(entities=[Entity(label="Person")], tables=[_HR]),
        )
        path = tmp_path / "hr.csv"
        path.write_text("employee_id,full_name,age\nE-1,Maya Ellison,34\nE-2,Tomas Reyes,47\n")
        await rag.ingest(str(path))
        summary = await rag.finalize()
        assert summary.probable_duplicates == []
        await rag.close()


# Pairs that denote one thing and must end up as one node.
_ONE_THING = [
    ("Northwind Energy", "Northwind Energy AS"),
    ("Kestrel Grid", "Kestrel Grid Ltd."),
    ("Globex Ltd", "Globex Limited"),
    ("Acme Corporation", "Acme Corp"),
    ("Jean-Luc Picard", "Jean Luc Picard"),
    ("Priya Raman", "Raman, Priya"),
    ("Nordic Transmission AS", "Nordic Transmission"),
    ("Bank of Norway", "BANK OF NORWAY"),
    ("O'Brien Holdings", "OBrien Holdings"),
    ("Müller GmbH", "Müller"),
    ("Smith  &  Sons", "Smith and Sons"),
    ("Acme, Inc.", "Acme Inc"),
    ("Ellison, Maya", "Maya Ellison"),
    # "Inc" marks a legal form and nothing else, so stripping it is correct here:
    # Alphabet Inc. and Alphabet are one company.
    ("Alphabet Inc", "Alphabet"),
    # A symbol glued to a word is read aloud as a word.
    ("C#", "C Sharp"),
    ("C++", "C plus plus"),
    ("Smith + Wesson", "Smith & Wesson"),
    # Initialisms still lose their dots next to a number, and a number keeps its
    # dots however the surrounding name is spelled.
    ("A.I. 2.0", "AI 2.0"),
    ("U.S. Route 66", "US Route 66"),
    ("Model 1.5", "MODEL 1.5"),
    ("Model 1.5.", "Model 1.5"),
    ("Release 1.12.2020", "release  1.12.2020"),
    # One name in half-width and full-width kana, with and without Arabic vowel
    # points, and with and without a variation selector.
    ("ﾊﾞﾘ", "バリ"),
    ("مُحَمَّد", "محمد"),
    ("葛\U000e0100城市", "葛城市"),
    # A dot after a vowel sign is an abbreviation mark too.
    ("बी.जे.पी.", "बीजेपी"),
    # A glued symbol after a kept mark is still read aloud.
    ("ド Sharp", "ド#"),
]

# Pairs that are two things. A merge deletes a node and cannot be undone, so
# every one of these is a correctness requirement, not a quality target.
_TWO_THINGS = [
    ("Maya Ellison", "Maya Ellis"),
    ("John Smith", "Jane Smith"),
    ("Northwind Energy", "Southwind Energy"),
    ("Acme Corporation", "Acme Industries"),
    ("Tomas Reyes", "Tomas Reyna"),
    ("Kestrel Grid", "Kestrel Power"),
    ("Priya Raman", "Priya Ramesh"),
    ("Bank of Norway", "Bank of Sweden"),
    ("Maya Ellison", "Ellison"),
    ("Acme Holdings", "Acme Ventures"),
    ("Nordic Energy", "Nordic Gas"),
    ("A & B Ltd", "A and C Ltd"),
    # A symbol glued to a word is part of the name. Splitting on it made these
    # one key each and merged three programming languages into one node.
    ("C", "C#"),
    ("C", "C++"),
    ("C#", "C++"),
    ("F", "F#"),
    ("A", "A+"),
    ("James Morgan", "Morgan James"),
    ("Grace Newman", "Newman Grace"),
    ("Stanley Morgan", "Morgan Stanley"),
    # Distinct surnames that differ only in a diacritic. An ASCII-only tokenizer
    # treats the accented letter as a separator and gives both the key "m ller".
    ("Müller", "Möller"),
    ("Jörg Schmidt", "Jürg Schmidt"),
    # A dot between digits is a decimal point or a date separator, not an
    # abbreviation mark. Removing it gave a version and a different number,
    # or two different dates, one key and merged them (#424).
    ("Model 1.5", "Model 15"),
    ("1.12.2020", "11.2.2020"),
    ("Release 1.12.2020", "Release 11.2.2020"),
    ("Python 3.10", "Python 3.1"),
    ("Python 3.10", "Python 31.0"),
    ("Version 1.5", "Version 1 5"),
    ("Model 1.5", "Model 1-5"),
    ("192.168.0.1", "19.216.80.1"),
    # Outside the accented scripts a mark is part of the spelling: Paris and
    # Bali, Kamal and Kamala, two Thai names, Kal and Kali in Bengali.
    ("パリ", "バリ"),
    ("कमल", "कमला"),
    ("มานี", "มานิ"),
    ("কাল", "কালী"),
    # A symbol glued after a kept mark is part of the name, as in C# and C.
    ("ド#", "ド"),
    ("सी#", "सी"),
    ("ド+", "ド&"),
]

# A parent and its subsidiary, separated only by a word that also marks a legal
# form. Both appear together in any filings, supplier or org-chart corpus, and
# they are different legal entities. Stripping a RUN of suffixes from the full
# reporting list merged every one of these and deleted a node.
_PARENT_AND_SUBSIDIARY = [
    ("Sony Group Corporation", "Sony Corporation"),
    ("Vodafone Group Plc", "Vodafone Limited"),
    ("Hyundai Motor Group", "Hyundai Motor Company"),
    ("Berkshire Hathaway Inc", "Berkshire Hathaway Holdings"),
    ("Roche Holding AG", "Roche AG"),
    # Not companies at all — ordinary words that happen to sit in the legal-form
    # list. "Lucio Co" is a real surname.
    ("Four Seasons Spa", "Four Seasons"),
    ("Blue Man Group", "Blue Man"),
    ("Lucio Co", "Lucio"),
]

_TWO_THINGS = _TWO_THINGS + _PARENT_AND_SUBSIDIARY

# The subset of _TWO_THINGS that is a pure reordering: same tokens, different
# order, different things. Named explicitly rather than sliced off the end of
# _TWO_THINGS, which silently picks up whatever was appended last.
_REORDERINGS = [
    ("James Morgan", "Morgan James"),
    ("Grace Newman", "Newman Grace"),
    ("Stanley Morgan", "Morgan Stanley"),
]

# Same surname, one given name written as an initial. No canonical form reaches
# these without also merging every other person sharing that surname and letter.
_LEFT_TO_THE_REPORT = [
    ("Maya Ellison", "M. Ellison"),
    ("Tomas Reyes", "T. Reyes"),
    ("J. R. R. Tolkien", "John Ronald Reuel Tolkien"),
]


class TestTheCanonicalKey:
    """The grouping key the exact-match merge uses.

    Exact lowercase equality was the old key, and it left "Globex Ltd" and
    "Globex Limited" as two organizations — one holding the address, the other
    the revenue, and every question needing both answered from half the facts.
    """

    @pytest.mark.parametrize(("a", "b"), _ONE_THING)
    def test_two_spellings_of_one_name_reduce_to_one_key(self, a, b):
        assert canonical_key(a) == canonical_key(b)

    @pytest.mark.parametrize(("a", "b"), _TWO_THINGS)
    def test_two_different_things_never_share_a_key(self, a, b):
        assert canonical_key(a) != canonical_key(b)

    @pytest.mark.parametrize(("a", "b"), _LEFT_TO_THE_REPORT)
    def test_what_the_key_cannot_reach_is_still_reported(self, a, b):
        """Nothing that is one thing may be *silently* missed.

        The key does not join these, which is correct — merging them would merge
        every M-surname person too. The requirement is that they do not fall
        through: each is a near miss the user is shown.
        """
        assert canonical_key(a) != canonical_key(b)
        assert why_same(a, b)

    @pytest.mark.parametrize(("a", "b"), _REORDERINGS)
    def test_a_bare_reordering_is_not_evidence_of_one_thing(self, a, b):
        """Why the key preserves word order instead of sorting tokens.

        Sorting buys exactly one extra join over these fixtures — "Priya Raman"
        with "Raman, Priya", which the comma rule already handles — and costs
        three wrong merges: two pairs of people whose given name is the other's
        surname, and "Stanley Morgan" with "Morgan Stanley", a person and a bank.
        This test exists to fail if anyone reintroduces the sort.
        """
        assert canonical_key(a) != canonical_key(b)
        assert sorted(canonical_key(a).split()) == sorted(canonical_key(b).split())

    @pytest.mark.parametrize(("a", "b"), _PARENT_AND_SUBSIDIARY)
    def test_a_parent_and_its_subsidiary_are_not_merged(self, a, b):
        """The word that separates them is also a legal form. It must survive.

        Found by an independent audit, not by this file's original fixtures — they
        were all variations on one theme and never covered a holdco. The merge
        deletes a node, so each of these was silent data loss on the default
        finalize() path.

        They stay visible: why_same still reports every one of them, because
        over-reporting costs a reader a line and over-merging costs them a node.
        """
        assert canonical_key(a) != canonical_key(b)
        assert why_same(a, b), "declined for the merge, but must still be reported"

    def test_only_one_trailing_legal_form_is_removed(self):
        """Popping a run is what collapsed "Sony Group Corporation" to "sony"."""
        assert canonical_key("Sony Group Corporation") == "sony group"
        assert canonical_key("Kestrel Grid Ltd.") == "kestrel grid"

    def test_a_comma_before_a_legal_form_is_not_an_inversion(self):
        """``Acme, Inc.`` is not surname-first.

        Un-inverting it would move "inc" to the front, where the trailing-suffix
        rule cannot see it, and "Acme, Inc." would stop matching "Acme Inc".
        """
        assert canonical_key("Acme, Inc.") == canonical_key("Acme Inc")
        assert canonical_key("Acme, Inc.") == canonical_key("Acme")

    def test_the_key_is_stable_under_the_noise_sources_actually_differ_in(self):
        assert canonical_key("  ACME   Corp.  ") == canonical_key("acme corporation")

    @pytest.mark.parametrize("name", ["日本電力", "Газпром", "Ελλάδα", "Müller"])
    def test_a_name_with_no_latin_letters_still_gets_a_key_of_its_own(self, name):
        """Otherwise every such name shares the empty key and merges into one node.

        An ASCII-only word class treats every non-Latin character as a separator,
        so "日本電力" and "Газпром" both reduce to "" — one group, under any label
        they share, collapsing to a single entity.
        """
        assert canonical_key(name)
        assert canonical_key(name) != canonical_key("Ελλάδα") or name == "Ελλάδα"

    def test_a_name_that_is_only_punctuation_yields_an_empty_key(self):
        """The caller falls back to the raw name; it must not group everything.

        An empty key would put every such entity in one group under a label and
        merge them into a single node.
        """
        assert canonical_key("---") == ""
        assert canonical_key("") == ""


def _survivor(group):
    """What the exact-match pass keeps: highest rank wins, as it sorts."""
    return sorted(group, key=_survivor_rank, reverse=True)[0]


class TestWhichSpellingSurvives:
    """Canonical grouping makes the survivor's *name* a real choice.

    Under exact-equality grouping every name in a group was identical, so which
    node survived could not change the name on the graph. Grouping by canonical
    key puts "Globex Ltd" and "Globex Limited" in one group, and the survivor's
    spelling is the one every later query and answer shows.
    """

    def test_the_written_out_spelling_wins(self):
        group = [
            {"id": "a", "name": "Globex Ltd", "description": "", "is_stub": None},
            {"id": "b", "name": "Globex Limited", "description": "", "is_stub": None},
        ]
        assert _survivor(group)["name"] == "Globex Limited"

    def test_a_declared_key_still_outranks_a_longer_name(self):
        """Name length is a tiebreak, not a promotion.

        A mapped node's id is recomputed from the declared key on every ingest;
        an extracted node's is not. Letting a longer extracted name win would
        drop the reproducible id and re-create it as a second node next ingest.
        """
        group = [
            {"id": "e-1__org", "name": "Globex", "description": "", "is_stub": False},
            {"id": "x", "name": "Globex Limited Group", "description": "", "is_stub": None},
        ]
        assert _survivor(group)["id"] == "e-1__org"

    def test_the_survivor_does_not_depend_on_the_order_rows_came_back(self):
        """Entities are fetched with no ORDER BY and list.sort is stable.

        Without a total ordering the same data can settle on a different display
        name from one finalize to the next.
        """
        group = [
            {"id": "a", "name": "Acme Co", "description": "x", "is_stub": None},
            {"id": "b", "name": "ACME CO", "description": "x", "is_stub": None},
            {"id": "c", "name": "acme co", "description": "x", "is_stub": None},
        ]
        winners = {
            _survivor([group[i], group[j], group[k]])["id"]
            for i, j, k in ((0, 1, 2), (2, 1, 0), (1, 0, 2), (1, 2, 0))
        }
        assert len(winners) == 1


class TestTheJoinAgainstARealGraph:
    """What canonical grouping is for: a table row and a prose mention of one
    thing, spelled differently, becoming one node instead of two.
    """

    async def test_a_row_and_a_prose_mention_spelled_differently_become_one_node(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """Exact equality left these as two organizations.

        One held the address the CSV knew, the other the revenue the report
        described, and any question needing both was answered from half the
        facts while looking answered.
        """
        rag = real_falkordb_rag_factory(
            llm=llm,
            resolver=resolver,
            ontology=Ontology(entities=[Entity(label="Organization")], tables=[_ORGS]),
        )
        await rag.query(
            "CREATE (:__Entity__:Organization {id:'globex_limited__organization', "
            "name:'Globex Limited', description:'the grid operator named in the review'})"
        )
        path = tmp_path / "orgs.csv"
        path.write_text("org_id,org_name,employee_count\nG-1,Globex Ltd,240\n")
        await rag.ingest(str(path))

        await rag.finalize()

        rows = await rag.query("MATCH (o:Organization) RETURN o.id, o.name")
        assert len(rows) == 1, f"expected one organization, got {rows}"
        # The mapped node survives, under the id its own name gives it. Identity
        # is the name for both halves now, so this is also exactly the id a
        # re-ingest of the same row recomputes.
        assert rows[0][0] == "globex_ltd__organization"
        await rag.close()

    async def test_two_rows_of_one_table_stay_apart_however_alike_the_names(
        self, real_falkordb_rag_factory, llm, resolver, tmp_path
    ):
        """The wider key must not overrule a declared key.

        A mapping that declares ``org_id`` is asserting that G-1 and G-2 are two
        organizations. That two of its rows happen to canonicalise together is
        not evidence against the thing the user declared.
        """
        rag = real_falkordb_rag_factory(
            llm=llm,
            resolver=resolver,
            ontology=Ontology(entities=[Entity(label="Organization")], tables=[_ORGS]),
        )
        path = tmp_path / "orgs.csv"
        path.write_text(
            "org_id,org_name,employee_count\nG-1,Globex Ltd,240\nG-2,Globex Limited,15\n"
        )
        await rag.ingest(str(path))

        await rag.finalize()

        rows = await rag.query("MATCH (o:Organization) RETURN o.id ORDER BY o.id")
        # Two names, two ids -- and the keys G-1 / G-2 say they are two things,
        # so the canonical-key merge leaves them alone.
        assert [r[0] for r in rows] == ["globex_limited__organization", "globex_ltd__organization"]
        await rag.close()
