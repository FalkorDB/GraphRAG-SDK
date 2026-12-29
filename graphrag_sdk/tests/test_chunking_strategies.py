"""Unit tests for chunking strategies.

Strategies under test:
  1. FixedSizeChunking        (char baseline, zero deps)
  2. SentenceTokenCapChunking (tiktoken, no LLM)
  3. ContextualChunking       (tiktoken + LLM — mock LLM used)
  4. CallableChunking         (adapts any function — sync & async)
  5. StructuralChunking       (Groups document elements based on structure, constrained by a token cap)
"""

from __future__ import annotations

import re

import pytest
import tiktoken

from graphrag_sdk.core.models import LLMResponse
from graphrag_sdk.core.providers import LLMBatchItem, LLMInterface
from graphrag_sdk.ingestion.chunking_strategies.callable_chunking import CallableChunking
from graphrag_sdk.ingestion.chunking_strategies.contextual_chunking import ContextualChunking
from graphrag_sdk.ingestion.chunking_strategies.fixed_size import FixedSizeChunking
from graphrag_sdk.ingestion.chunking_strategies.sentence_token_cap import SentenceTokenCapChunking
from graphrag_sdk.ingestion.chunking_strategies.structural_chunking import StructuralChunking

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

SAMPLE_TEXT = (
    "Alice walked to the market on a bright Tuesday morning. "
    "She bought apples, bread, and a bunch of fresh herbs. "
    "The market was busy with vendors calling out their wares. "
    "Bob met her near the cheese stall and they talked for a while. "
    "He mentioned that the old library on Elm Street had finally reopened. "
    "Alice was delighted; she had been waiting months to return to that reading room. "
    "The librarian, an elderly woman named Clara, greeted them warmly. "
    "Clara had worked there for over thirty years and knew every shelf by heart. "
    "Bob borrowed three books on local history while Alice chose a novel. "
    "They left the library just as the afternoon rain began to fall."
)


# ---------------------------------------------------------------------------
# Mock LLM for ContextualChunking
# ---------------------------------------------------------------------------


class _ContextualMockLLM(LLMInterface):
    """Minimal LLM that satisfies ContextualChunking's abatch_invoke requirement."""

    def __init__(self, content: str = "[context summary]") -> None:
        super().__init__(model_name="mock-contextual")
        self.prompts: list[str] = []
        self.content = content

    def invoke(self, prompt: str, **kwargs) -> LLMResponse:
        return LLMResponse(content=self.content)

    async def abatch_invoke(self, prompts: list[str], **kwargs) -> list[LLMBatchItem]:
        self.prompts = list(prompts)
        return [
            LLMBatchItem(index=i, response=LLMResponse(content=self.content))
            for i in range(len(prompts))
        ]


# ---------------------------------------------------------------------------
# 1. FixedSizeChunking
# ---------------------------------------------------------------------------


class TestFixedSizeChunking:
    async def test_produces_chunks(self, ctx):
        chunker = FixedSizeChunking(chunk_size=100, chunk_overlap=10)
        result = await chunker.chunk(SAMPLE_TEXT, ctx)
        assert len(result.chunks) >= 1

    async def test_empty_input(self, ctx):
        chunker = FixedSizeChunking(chunk_size=100, chunk_overlap=0)
        result = await chunker.chunk("", ctx)
        assert result.chunks == []

    async def test_sequential_indices(self, ctx):
        chunker = FixedSizeChunking(chunk_size=50, chunk_overlap=0)
        result = await chunker.chunk(SAMPLE_TEXT, ctx)
        for i, chunk in enumerate(result.chunks):
            assert chunk.index == i

    async def test_no_empty_chunks(self, ctx):
        chunker = FixedSizeChunking(chunk_size=50, chunk_overlap=5)
        result = await chunker.chunk(SAMPLE_TEXT, ctx)
        for chunk in result.chunks:
            assert chunk.text.strip() != ""

    async def test_chunk_size_respected(self, ctx):
        chunk_size = 80
        chunker = FixedSizeChunking(chunk_size=chunk_size, chunk_overlap=0)
        result = await chunker.chunk(SAMPLE_TEXT, ctx)
        # All chunks except possibly the last should be exactly chunk_size
        for chunk in result.chunks[:-1]:
            assert len(chunk.text) == chunk_size


# ---------------------------------------------------------------------------
# 2. SentenceTokenCapChunking
# ---------------------------------------------------------------------------


class TestSentenceTokenCapChunking:
    @pytest.mark.parametrize(
        "sentence", ["今天下雨。", "本当ですか？", "आज बारिश है। ", "هل تمطر؟ "]
    )
    async def test_multilingual_sentence_boundaries(self, ctx, sentence):
        result = await SentenceTokenCapChunking().chunk(sentence * 200, ctx)
        assert len(result.chunks) > 1
        enc = tiktoken.get_encoding("cl100k_base")
        for chunk in result.chunks:
            assert chunk.text == (sentence * chunk.metadata["sentence_count"]).strip()
            assert len(enc.encode(chunk.text)) == chunk.metadata["token_count"] <= 384

    @pytest.mark.parametrize(
        "sentences",
        [
            ["今天天气太好了！！！", "明天去公园散步。"],
            ["本当ですか？！", "信じられない。"],
            ["他说：「今天下雨。」", "然后走了。"],
            ["他说：“今天下雨。”", "然后走了。"],
            ["（今天下雨。）", "然后走了。"],
        ],
    )
    async def test_cjk_sentence_keeps_its_closing_punctuation(self, ctx, sentences):
        chunker = SentenceTokenCapChunking(max_tokens=1, overlap_sentences=0)
        result = await chunker.chunk("".join(sentences), ctx)
        assert [c.text for c in result.chunks] == sentences
        assert [c.metadata["sentence_count"] for c in result.chunks] == [1, 1]

    async def test_the_cap_holds_when_unspaced_sentences_merge_into_more_tokens(self, ctx):
        """Two CJK sentences can encode to more tokens together than apart."""
        text = "甲！“A。”" * 100
        enc = tiktoken.get_encoding("cl100k_base")
        assert len(enc.encode("甲！“A。”")) > len(enc.encode("甲！")) + len(enc.encode("“A。”"))

        result = await SentenceTokenCapChunking(overlap_sentences=0).chunk(text, ctx)
        assert "".join(c.text for c in result.chunks) == text
        for chunk in result.chunks:
            assert len(enc.encode(chunk.text)) == chunk.metadata["token_count"] <= 384

    async def test_max_overlap_fraction_counts_unspaced_sentences_joined(self, ctx):
        chunker = SentenceTokenCapChunking(
            max_tokens=60, overlap_sentences=100, max_overlap_fraction=0.5
        )
        result = await chunker.chunk("甲！“A。”" * 100, ctx)
        enc = tiktoken.get_encoding("cl100k_base")
        for chunk in result.chunks[:-1]:
            pieces = re.findall("甲！|“A。”", chunk.text)
            repeated = "".join(pieces[len(pieces) - chunk.metadata["overlap_sentences"] :])
            assert len(enc.encode(repeated)) <= chunk.metadata["token_count"] * 0.5

    async def test_produces_chunks(self, ctx):
        chunker = SentenceTokenCapChunking(max_tokens=100, overlap_sentences=1)
        result = await chunker.chunk(SAMPLE_TEXT, ctx)
        assert len(result.chunks) >= 1

    async def test_empty_input(self, ctx):
        chunker = SentenceTokenCapChunking(max_tokens=512, overlap_sentences=0)
        result = await chunker.chunk("", ctx)
        assert result.chunks == []

    async def test_sequential_indices(self, ctx):
        chunker = SentenceTokenCapChunking(max_tokens=80, overlap_sentences=1)
        result = await chunker.chunk(SAMPLE_TEXT, ctx)
        for i, chunk in enumerate(result.chunks):
            assert chunk.index == i

    async def test_no_empty_chunk_text(self, ctx):
        chunker = SentenceTokenCapChunking(max_tokens=80, overlap_sentences=1)
        result = await chunker.chunk(SAMPLE_TEXT, ctx)
        for chunk in result.chunks:
            assert chunk.text.strip() != ""

    async def test_metadata_has_strategy(self, ctx):
        chunker = SentenceTokenCapChunking(max_tokens=512, overlap_sentences=2)
        result = await chunker.chunk(SAMPLE_TEXT, ctx)
        assert len(result.chunks) >= 1
        assert "strategy" in result.chunks[0].metadata

    async def test_the_cap_counts_the_joined_chunk_not_the_sentences_added_up(self, ctx):
        """Two short sentences fit a cap equal to their joined token count;
        adding the per-sentence counts up overstates the chunk and splits it."""
        import tiktoken

        text = "Hello. World."
        joined_tokens = len(tiktoken.get_encoding("cl100k_base").encode(text))
        chunker = SentenceTokenCapChunking(max_tokens=joined_tokens, overlap_sentences=0)
        result = await chunker.chunk(text, ctx)
        assert [c.text for c in result.chunks] == [text]
        assert result.chunks[0].metadata["token_count"] == joined_tokens

    async def test_token_count_matches_the_text_of_every_chunk(self, ctx):
        """The count is carried forward as sentences are appended, so a chunk
        that drifts from its own text would report a count nobody could check."""
        import tiktoken

        enc = tiktoken.get_encoding("cl100k_base")
        text = " ".join(f"Sentence number {i} has a few words in it." for i in range(300))
        chunker = SentenceTokenCapChunking(max_tokens=96, overlap_sentences=2)
        result = await chunker.chunk(text, ctx)
        assert len(result.chunks) > 1
        for chunk in result.chunks:
            assert chunk.metadata["token_count"] == len(enc.encode(chunk.text))
            assert chunk.metadata["token_count"] <= 96

    async def test_max_overlap_fraction_caps_the_repeated_tokens(self, ctx):
        text = (
            "Alpha is short. Beta is a much longer sentence with many more words in it. "
            "Gamma is short. " + "Huge " * 60 + "end. Tail one. Tail two."
        )
        plain = await SentenceTokenCapChunking(max_tokens=30, overlap_sentences=2).chunk(text, ctx)
        capped = await SentenceTokenCapChunking(
            max_tokens=30, overlap_sentences=2, max_overlap_fraction=0.5
        ).chunk(text, ctx)
        # Without the fraction the long Beta sentence is repeated; with it only
        # Gamma is, so the next chunk advances by more than half the tokens.
        assert plain.chunks[1].text.startswith("Beta")
        assert plain.chunks[0].metadata["overlap_sentences"] == 2
        assert capped.chunks[1].text == "Gamma is short."
        assert capped.chunks[0].metadata["overlap_sentences"] == 1
        # The oversized sentence is a chunk of its own and repeats nothing.
        huge = next(c for c in capped.chunks if c.text.startswith("Huge"))
        assert huge.metadata["token_count"] > 30
        assert huge.metadata["overlap_sentences"] == 0
        assert capped.chunks[-1].metadata["overlap_sentences"] == 0

    async def test_one_large_last_sentence_drops_the_overlap_to_zero(self, ctx):
        text = "Alpha is short. " + "Beta " * 15 + "end. Gamma is short."
        out = await SentenceTokenCapChunking(
            max_tokens=24, overlap_sentences=2, max_overlap_fraction=0.5
        ).chunk(text, ctx)
        assert out.chunks[0].text.endswith("Beta end.")
        assert out.chunks[0].metadata["overlap_sentences"] == 0
        assert out.chunks[1].text == "Gamma is short."

    async def test_small_cap_more_chunks_than_large(self, ctx):
        small = await SentenceTokenCapChunking(max_tokens=30, overlap_sentences=0).chunk(
            SAMPLE_TEXT, ctx
        )
        large = await SentenceTokenCapChunking(max_tokens=512, overlap_sentences=0).chunk(
            SAMPLE_TEXT, ctx
        )
        assert len(small.chunks) >= len(large.chunks)

    @pytest.mark.parametrize("marker", ["<|endoftext|>", "<|fim_prefix|>"])
    async def test_special_token_text_counted_as_ordinary(self, ctx, marker):
        """A literal special-token string in the source is ordinary text.

        tiktoken's default encode() raises ValueError for it.
        """
        text = f"GPT-2 marks document boundaries with the token {marker}."
        chunker = SentenceTokenCapChunking(max_tokens=512, overlap_sentences=0)
        result = await chunker.chunk(text, ctx)
        assert len(result.chunks) == 1
        chunk = result.chunks[0]
        assert marker in chunk.text
        enc = tiktoken.get_encoding("cl100k_base")
        assert chunk.metadata["token_count"] == len(enc.encode_ordinary(chunk.text))


# ---------------------------------------------------------------------------
# 3. ContextualChunking
# ---------------------------------------------------------------------------


class TestContextualChunking:
    async def test_produces_chunks(self, ctx):
        chunker = ContextualChunking(llm=_ContextualMockLLM(), max_tokens=200, overlap_sentences=1)
        result = await chunker.chunk(SAMPLE_TEXT, ctx)
        assert len(result.chunks) >= 1

    async def test_empty_input(self, ctx):
        chunker = ContextualChunking(llm=_ContextualMockLLM(), max_tokens=512)
        result = await chunker.chunk("", ctx)
        assert result.chunks == []

    async def test_sequential_indices(self, ctx):
        chunker = ContextualChunking(llm=_ContextualMockLLM(), max_tokens=200, overlap_sentences=1)
        result = await chunker.chunk(SAMPLE_TEXT, ctx)
        for i, chunk in enumerate(result.chunks):
            assert chunk.index == i

    async def test_truncated_reference_does_not_cut_a_character(self, ctx):
        """A cut that lands inside a character must not leave U+FFFD in the prompt (#472 item 3)."""
        llm = _ContextualMockLLM()
        document = "hello " * 40 + "\u6f22 tail"
        enc = tiktoken.get_encoding("cl100k_base")
        tokens = enc.encode(document)
        cut = next(n for n in range(1, len(tokens)) if "\ufffd" in enc.decode(tokens[:n]))

        chunker = ContextualChunking(llm=llm, max_tokens=512, max_document_tokens=cut)
        await chunker.chunk(document, ctx)

        assert llm.prompts
        assert "\ufffd" not in llm.prompts[0]

    @pytest.mark.parametrize(
        "document",
        [
            "A {chunk_text} B",
            "A {full_document} B",
            "{chunk_text}{full_document} {{chunk_text}} {0} {} %s",
        ],
    )
    async def test_literal_placeholders_in_source_are_not_substituted(self, ctx, document):
        """Placeholder-like text in the document or chunk must reach the LLM verbatim (#429)."""
        llm = _ContextualMockLLM()
        chunker = ContextualChunking(
            llm=llm, base_chunker=FixedSizeChunking(chunk_size=8, chunk_overlap=2)
        )
        result = await chunker.chunk(document, ctx)

        assert len(llm.prompts) == len(result.chunks) >= 2
        for prompt, chunk in zip(llm.prompts, result.chunks):
            doc_section = prompt.split("<document>\n", 1)[1].split("\n</document>", 1)[0]
            chunk_section = prompt.split("<chunk>\n", 1)[1].split("\n</chunk>", 1)[0]
            assert doc_section == document
            assert chunk_section == chunk.metadata["original_chunk"]

    async def test_context_prefix_prepended(self, ctx):
        chunker = ContextualChunking(llm=_ContextualMockLLM(), max_tokens=200, overlap_sentences=1)
        result = await chunker.chunk(SAMPLE_TEXT, ctx)
        # Every chunk should contain the mock context string
        for chunk in result.chunks:
            assert "[context summary]" in chunk.text

    async def test_metadata_has_context_prefix(self, ctx):
        chunker = ContextualChunking(llm=_ContextualMockLLM(), max_tokens=512)
        result = await chunker.chunk(SAMPLE_TEXT, ctx)
        assert len(result.chunks) >= 1
        assert "context_prefix" in result.chunks[0].metadata
        assert "original_chunk" in result.chunks[0].metadata

    async def test_metadata_strategy_is_contextual_chunking(self, ctx):
        """metadata['strategy'] must always equal 'contextual_chunking'.

        Regression: a previous refactor silently overwrote the strategy key
        without setting it to the contextual value, breaking any downstream
        code that filters chunks by metadata['strategy'].
        """
        chunker = ContextualChunking(llm=_ContextualMockLLM(), max_tokens=512)
        result = await chunker.chunk(SAMPLE_TEXT, ctx)
        assert len(result.chunks) >= 1
        for chunk in result.chunks:
            assert chunk.metadata.get("strategy") == "contextual_chunking"

    async def test_metadata_base_strategy_preserved(self, ctx):
        """metadata['base_strategy'] must reflect the underlying chunker's strategy.

        When a caller wraps e.g. StructuralChunking inside
        ContextualChunking, the original strategy name must be kept so that
        provenance information is not silently discarded.
        """
        chunker = ContextualChunking(
            llm=_ContextualMockLLM(),
            base_chunker=StructuralChunking(max_tokens=512, overlap_sentences=2),
        )
        result = await chunker.chunk(SAMPLE_TEXT, ctx)
        assert len(result.chunks) >= 1
        for chunk in result.chunks:
            # base_strategy must be the value that StructuralChunking wrote
            assert "base_strategy" in chunk.metadata
            assert chunk.metadata["strategy"] == "contextual_chunking"

    def test_raises_on_conflicting_kwargs(self):
        """Passing shorthand kwargs alongside base_chunker must raise TypeError.

        The parameters max_tokens and overlap_sentences are only meaningful
        when ContextualChunking builds the default base chunker.
        Accepting them silently when base_chunker is supplied would mislead
        callers into believing those values take effect.
        """
        with pytest.raises(TypeError, match="cannot be used together with 'base_chunker'"):
            ContextualChunking(
                llm=_ContextualMockLLM(),
                base_chunker=StructuralChunking(max_tokens=256),
                max_tokens=512,  # dead — should blow up
            )


    async def test_document_limit_inherits_base_chunker_encoding(self, ctx):
        """max_document_tokens must be counted with the base chunker's encoding.

        Regression (#445): with a custom base chunker the document limit was
        always counted with cl100k_base. "cly" is one cl100k_base token but
        two r50k_base tokens ("c" + "ly"), so an r50k_base sentence chunker
        with max_document_tokens=1 must truncate the document in the prompt
        to "c" instead of sending it whole. r50k_base exists across the
        whole supported tiktoken range (>=0.5,<1.0), unlike o200k_base.
        """
        llm = _ContextualMockLLM()
        chunker = ContextualChunking(
            llm=llm,
            base_chunker=SentenceTokenCapChunking(encoding_name="r50k_base"),
            max_document_tokens=1,
        )
        assert chunker.encoding_name == "r50k_base"
        result = await chunker.chunk("cly", ctx)
        assert len(result.chunks) == 1
        document_section = llm.prompts[0].split("<document>\n")[1].split("\n</document>")[0]
        assert document_section == "c"

    async def test_document_limit_explicit_encoding_overrides_base(self, ctx):
        """encoding_name may accompany a custom base chunker as an override.

        Base chunkers without a tokenizer (here FixedSizeChunking) otherwise
        have no way to select the encoding used for the document limit.
        """
        llm = _ContextualMockLLM()
        chunker = ContextualChunking(
            llm=llm,
            base_chunker=FixedSizeChunking(chunk_size=100, chunk_overlap=0),
            encoding_name="r50k_base",
            max_document_tokens=1,
        )
        assert chunker.encoding_name == "r50k_base"
        await chunker.chunk("cly", ctx)
        document_section = llm.prompts[0].split("<document>\n")[1].split("\n</document>")[0]
        assert document_section == "c"

    async def test_unsupported_inherited_encoding_falls_back(self, ctx):
        """A non-tiktoken base encoding_name must not break chunking.

        A custom base chunker may carry an ``encoding_name`` that means
        something else to it (e.g. "utf-8" for byte counting). Inheriting
        that value verbatim would make tiktoken raise ValueError, although
        the same setup worked before encoding inheritance existed. The
        document limit must fall back to cl100k_base instead.
        """
        base_chunker = FixedSizeChunking(chunk_size=100, chunk_overlap=0)
        base_chunker.encoding_name = "utf-8"
        llm = _ContextualMockLLM()
        chunker = ContextualChunking(
            llm=llm, base_chunker=base_chunker, max_document_tokens=1
        )
        assert chunker.encoding_name == "cl100k_base"
        result = await chunker.chunk("hello world", ctx)
        assert len(result.chunks) == 1
        # The 1-token limit must actually truncate via the fallback
        # encoding: "hello" is the first cl100k_base token.
        document_section = llm.prompts[0].split("<document>\n")[1].split("\n</document>")[0]
        assert document_section == "hello"

    def test_inherited_encoding_validated_without_loading_tokenizer(self, monkeypatch):
        """Construction must not load the inherited tokenizer.

        With an empty tiktoken cache and no network, loading the BPE data
        during __init__ raises before chunking starts. The inherited name
        must be validated without calling get_encoding().
        """
        def _no_load(name):
            raise AssertionError(f"tokenizer loaded during construction: {name}")

        monkeypatch.setattr(
            "graphrag_sdk.ingestion.chunking_strategies"
            ".contextual_chunking.tiktoken.get_encoding",
            _no_load,
        )
        base_chunker = FixedSizeChunking(chunk_size=100, chunk_overlap=0)
        base_chunker.encoding_name = "r50k_base"
        chunker = ContextualChunking(llm=_ContextualMockLLM(), base_chunker=base_chunker)
        assert chunker.encoding_name == "r50k_base"

        base_chunker.encoding_name = "utf-8"
        chunker = ContextualChunking(llm=_ContextualMockLLM(), base_chunker=base_chunker)
        assert chunker.encoding_name == "cl100k_base"

    async def test_special_token_in_llm_context_counted_as_ordinary_text(self, ctx):
        """A literal special-token string in LLM output must not raise.

        Counting enriched text with the default encode() raises ValueError
        when the context contains e.g. "<|endoftext|>" (cl100k_base) or
        "<|start|>" (o200k_harmony); it is ordinary input for counting.
        """
        chunker = ContextualChunking(
            llm=_ContextualMockLLM(content="<|endoftext|> context"),
            max_tokens=512,
        )
        result = await chunker.chunk("hello world", ctx)
        assert len(result.chunks) == 1
        chunk = result.chunks[0]
        assert "<|endoftext|>" in chunk.text
        enc = tiktoken.get_encoding("cl100k_base")
        assert chunk.metadata["token_count"] == len(enc.encode_ordinary(chunk.text))


# ---------------------------------------------------------------------------
# 4. CallableChunking
# ---------------------------------------------------------------------------


class TestCallableChunking:
    """Tests for the framework-agnostic callable adapter."""

    async def test_sync_function(self, ctx):
        chunker = CallableChunking(lambda text: text.split(". "))
        result = await chunker.chunk(SAMPLE_TEXT, ctx)
        assert len(result.chunks) >= 1

    async def test_async_function(self, ctx):
        async def async_split(text: str) -> list[str]:
            return text.split(". ")

        chunker = CallableChunking(async_split)
        result = await chunker.chunk(SAMPLE_TEXT, ctx)
        assert len(result.chunks) >= 1

    async def test_async_callable_object(self, ctx):
        class AsyncSplitter:
            async def __call__(self, text: str) -> list[str]:
                return text.split(". ")

        chunker = CallableChunking(AsyncSplitter())
        result = await chunker.chunk(SAMPLE_TEXT, ctx)
        assert len(result.chunks) == len(SAMPLE_TEXT.split(". "))

    async def test_empty_input(self, ctx):
        chunker = CallableChunking(lambda text: text.split("\n\n"))
        result = await chunker.chunk("", ctx)
        assert result.chunks == []

    async def test_filters_whitespace_only_chunks(self, ctx):
        chunker = CallableChunking(lambda text: ["hello", "  ", "", "world"])
        result = await chunker.chunk("ignored", ctx)
        assert len(result.chunks) == 2
        assert result.chunks[0].text == "hello"
        assert result.chunks[1].text == "world"

    async def test_sequential_indices(self, ctx):
        chunker = CallableChunking(lambda text: text.split(". "))
        result = await chunker.chunk(SAMPLE_TEXT, ctx)
        for i, chunk in enumerate(result.chunks):
            assert chunk.index == i

    async def test_metadata_has_strategy(self, ctx):
        chunker = CallableChunking(lambda text: text.split(". "), strategy_name="sentence_split")
        result = await chunker.chunk(SAMPLE_TEXT, ctx)
        assert len(result.chunks) >= 1
        assert result.chunks[0].metadata["strategy"] == "sentence_split"

    async def test_default_strategy_name(self, ctx):
        chunker = CallableChunking(lambda text: [text])
        result = await chunker.chunk(SAMPLE_TEXT, ctx)
        assert result.chunks[0].metadata["strategy"] == "custom"

    async def test_metadata_has_char_count(self, ctx):
        chunker = CallableChunking(lambda text: [text])
        result = await chunker.chunk(SAMPLE_TEXT, ctx)
        assert result.chunks[0].metadata["char_count"] == len(SAMPLE_TEXT)

    async def test_callable_class(self, ctx):
        """A class with __call__ should work too."""

        class ParagraphSplitter:
            def __call__(self, text: str) -> list[str]:
                return text.split("\n\n")

        chunker = CallableChunking(ParagraphSplitter())
        result = await chunker.chunk("Part one.\n\nPart two.", ctx)
        assert len(result.chunks) == 2


class TestStructuralChunking:
    async def test_chunk_with_elements(self, ctx):
        from graphrag_sdk.core.models import DocumentElement, DocumentInfo, DocumentOutput
        from graphrag_sdk.ingestion.chunking_strategies.structural_chunking import (
            StructuralChunking,
        )

        # Create elements
        elements = [
            DocumentElement(type="header", content="# Title", breadcrumbs=["Title"]),
            DocumentElement(type="paragraph", content="Intro.", breadcrumbs=["Title"]),
            DocumentElement(type="paragraph", content="P2.", breadcrumbs=["Title"]),
        ]
        doc = DocumentOutput(
            text="# Title\n\nIntro.\n\nP2.",
            document_info=DocumentInfo(path="test.md"),
            elements=elements,
        )

        # max_tokens=100 ensures they group together
        chunker = StructuralChunking(max_tokens=100)
        result = await chunker.chunk_document(doc, ctx)

        assert len(result.chunks) == 1
        text = result.chunks[0].text
        # Header text has prefix but since it's a header we avoided duplicating.
        # Actually in our code, if prefix is present but it's not a header it gets added.
        assert "Title\nIntro." in result.chunks[0].text
        assert "Title\nP2." in result.chunks[0].text

    async def test_fallback_when_oversized(self, ctx):
        from graphrag_sdk.core.models import DocumentElement, DocumentInfo, DocumentOutput
        from graphrag_sdk.ingestion.chunking_strategies.structural_chunking import (
            StructuralChunking,
        )

        # A very large paragraph
        large_content = "Word. " * 50
        elements = [DocumentElement(type="paragraph", content=large_content, breadcrumbs=["H1"])]
        doc = DocumentOutput(
            text=large_content,
            document_info=DocumentInfo(path="test.md"),
            elements=elements,
        )

        chunker = StructuralChunking(max_tokens=10)
        result = await chunker.chunk_document(doc, ctx)

        assert len(result.chunks) > 1

        total_parts = len(result.chunks)
        for i, chunk in enumerate(result.chunks, start=1):
            assert f"H1 [Part {i}/{total_parts}]" in chunk.text

    def test_raises_on_conflicting_kwargs(self):
        """Passing shorthand kwargs alongside fallback_chunker must raise TypeError."""
        from graphrag_sdk.ingestion.chunking_strategies.structural_chunking import (
            StructuralChunking,
        )
        from graphrag_sdk.ingestion.chunking_strategies.fixed_size import FixedSizeChunking

        with pytest.raises(TypeError, match="cannot be used together with 'fallback_chunker'"):
            StructuralChunking(
                fallback_chunker=FixedSizeChunking(chunk_size=200),
                overlap_sentences=5,
            )

    async def test_grouping_uses_the_fallback_token_cap(self, ctx):
        from graphrag_sdk.core.models import DocumentElement, DocumentInfo, DocumentOutput
        from graphrag_sdk.ingestion.chunking_strategies.sentence_token_cap import (
            SentenceTokenCapChunking,
        )
        from graphrag_sdk.ingestion.chunking_strategies.structural_chunking import (
            StructuralChunking,
        )

        doc = DocumentOutput(
            text="Hello.\n\nWorld.",
            document_info=DocumentInfo(path="test.md"),
            elements=[
                DocumentElement(type="paragraph", content="Hello."),
                DocumentElement(type="paragraph", content="World."),
            ],
        )
        fallback = SentenceTokenCapChunking(
            max_tokens=2, overlap_sentences=0, encoding_name="p50k_base"
        )
        chunker = StructuralChunking(fallback_chunker=fallback)
        result = await chunker.chunk_document(doc, ctx)

        assert [c.text for c in result.chunks] == ["Hello.", "World."]
        assert all(c.metadata["token_count"] <= 2 for c in result.chunks)
        assert chunker.encoding_name == "p50k_base"

    def test_fallback_without_a_token_cap_keeps_the_defaults(self):
        from graphrag_sdk.ingestion.chunking_strategies.fixed_size import FixedSizeChunking
        from graphrag_sdk.ingestion.chunking_strategies.structural_chunking import (
            StructuralChunking,
        )

        chunker = StructuralChunking(fallback_chunker=FixedSizeChunking(chunk_size=200))
        assert (chunker.max_tokens, chunker.encoding_name) == (384, "cl100k_base")

    @pytest.mark.parametrize(
        ("cap", "error"),
        [("512", TypeError), (True, TypeError), (2.5, TypeError), (0, ValueError)],
    )
    def test_fallback_token_cap_must_be_a_positive_int(self, cap, error):
        from graphrag_sdk.ingestion.chunking_strategies.fixed_size import FixedSizeChunking
        from graphrag_sdk.ingestion.chunking_strategies.structural_chunking import (
            StructuralChunking,
        )

        fallback = FixedSizeChunking(chunk_size=200)
        fallback.max_tokens = cap
        with pytest.raises(error, match="fallback chunker's 'max_tokens'"):
            StructuralChunking(fallback_chunker=fallback)

    def test_fallback_encoding_unknown_to_tiktoken_is_not_used(self):
        from graphrag_sdk.ingestion.chunking_strategies.fixed_size import FixedSizeChunking
        from graphrag_sdk.ingestion.chunking_strategies.structural_chunking import (
            StructuralChunking,
        )

        fallback = FixedSizeChunking(chunk_size=200)
        fallback.encoding_name = "utf-8"
        assert StructuralChunking(fallback_chunker=fallback).encoding_name == "cl100k_base"

    async def test_no_elements_fallback(self, ctx):
        from graphrag_sdk.core.models import DocumentInfo, DocumentOutput
        from graphrag_sdk.ingestion.chunking_strategies.structural_chunking import (
            StructuralChunking,
        )

        doc = DocumentOutput(
            text="Just some text. More text.",
            document_info=DocumentInfo(path="test.txt"),
            elements=None,
        )

        chunker = StructuralChunking(max_tokens=50)
        result = await chunker.chunk_document(doc, ctx)

        assert len(result.chunks) == 1
        assert result.chunks[0].text == "Just some text. More text."

    async def test_flatten_nested_elements(self, ctx):
        from graphrag_sdk.core.models import DocumentElement, DocumentInfo, DocumentOutput
        from graphrag_sdk.ingestion.chunking_strategies.structural_chunking import (
            StructuralChunking,
        )

        nested_elements = [
            DocumentElement(
                type="header",
                content="# Root",
                breadcrumbs=["Root"],
                children=[
                    DocumentElement(
                        type="paragraph",
                        content="Child 1.",
                        breadcrumbs=["Root", "Child 1"],
                        children=[
                            DocumentElement(
                                type="paragraph",
                                content="Grandchild.",
                                breadcrumbs=["Root", "Child 1", "Grandchild"],
                            )
                        ],
                    ),
                    DocumentElement(
                        type="paragraph",
                        content="Child 2.",
                        breadcrumbs=["Root", "Child 2"],
                    ),
                ],
            )
        ]

        doc = DocumentOutput(
            text="ignored",
            document_info=DocumentInfo(path="test.txt"),
            elements=nested_elements,
        )

        chunker = StructuralChunking(max_tokens=100)
        result = await chunker.chunk_document(doc, ctx)

        assert len(result.chunks) == 1
        # The flattened elements should be: Root, Child 1, Grandchild, Child 2
        # And they should all be in the same chunk since max_tokens=100
        text = result.chunks[0].text
        assert "Root\n# Root" in text or "# Root" in text
        assert "Root > Child 1\nChild 1." in text
        assert "Root > Child 1 > Grandchild\nGrandchild." in text
        assert "Root > Child 2\nChild 2." in text

    async def test_metadata_breadcrumbs_in_normal_chunk(self, ctx):
        """Buffered chunks must carry the union of their elements' breadcrumbs.

        The lexical-graph step spreads chunk.metadata onto Chunk node properties,
        so breadcrumbs become graph-queryable without any extra pipeline work.
        """
        from graphrag_sdk.core.models import DocumentElement, DocumentInfo, DocumentOutput
        from graphrag_sdk.ingestion.chunking_strategies.structural_chunking import (
            StructuralChunking,
        )

        elements = [
            DocumentElement(type="header", content="Title", breadcrumbs=["Title"]),
            DocumentElement(type="paragraph", content="Intro.", breadcrumbs=["Title"]),
            DocumentElement(type="paragraph", content="Detail.", breadcrumbs=["Title", "Sub"]),
        ]
        doc = DocumentOutput(
            text="Title\n\nIntro.\n\nDetail.",
            document_info=DocumentInfo(path="test.md"),
            elements=elements,
        )

        chunker = StructuralChunking(max_tokens=200)
        result = await chunker.chunk_document(doc, ctx)

        # All three elements fit in a single buffer → one chunk
        assert len(result.chunks) == 1
        meta = result.chunks[0].metadata
        assert "breadcrumbs" in meta
        # Must contain every unique breadcrumb seen across all elements in the chunk
        assert "Title" in meta["breadcrumbs"]
        assert "Sub" in meta["breadcrumbs"]

    async def test_metadata_breadcrumbs_in_oversized_fallback(self, ctx):
        """Fallback chunks (oversized elements) must also carry breadcrumbs."""
        from graphrag_sdk.core.models import DocumentElement, DocumentInfo, DocumentOutput
        from graphrag_sdk.ingestion.chunking_strategies.structural_chunking import (
            StructuralChunking,
        )

        large_content = "Word. " * 50
        elements = [
            DocumentElement(
                type="paragraph",
                content=large_content,
                breadcrumbs=["Chapter", "Section"],
            )
        ]
        doc = DocumentOutput(
            text=large_content,
            document_info=DocumentInfo(path="test.md"),
            elements=elements,
        )

        chunker = StructuralChunking(max_tokens=10)
        result = await chunker.chunk_document(doc, ctx)

        assert len(result.chunks) > 1
        for chunk in result.chunks:
            assert "breadcrumbs" in chunk.metadata
            assert chunk.metadata["breadcrumbs"] == ["Chapter", "Section"]

    async def test_special_token_text_counted_as_ordinary(self, ctx):
        """A literal special-token string in an element must not raise."""
        from graphrag_sdk.core.models import DocumentElement, DocumentInfo, DocumentOutput

        content = "GPT-2 marks document boundaries with the token <|endoftext|>."
        doc = DocumentOutput(
            text=content,
            document_info=DocumentInfo(path="test.md"),
            elements=[DocumentElement(type="paragraph", content=content, breadcrumbs=["H1"])],
        )

        result = await StructuralChunking(max_tokens=100).chunk_document(doc, ctx)

        assert len(result.chunks) == 1
        chunk = result.chunks[0]
        assert "<|endoftext|>" in chunk.text
        enc = tiktoken.get_encoding("cl100k_base")
        assert chunk.metadata["token_count"] == len(enc.encode_ordinary(chunk.text))

    async def test_special_token_text_counted_in_oversized_fallback(self, ctx):
        """The oversized-element path re-counts each prefixed fallback chunk."""
        from graphrag_sdk.core.models import DocumentElement, DocumentInfo, DocumentOutput

        content = "Word. " * 50 + "Then <|endoftext|> follows."
        doc = DocumentOutput(
            text=content,
            document_info=DocumentInfo(path="test.md"),
            elements=[DocumentElement(type="paragraph", content=content, breadcrumbs=["H1"])],
        )

        result = await StructuralChunking(max_tokens=10).chunk_document(doc, ctx)

        assert len(result.chunks) > 1
        assert any("<|endoftext|>" in chunk.text for chunk in result.chunks)

    async def test_special_token_text_in_plain_text_fallback(self, ctx):
        """Without elements, chunk() delegates to the sentence chunker."""
        text = "GPT-2 marks document boundaries with the token <|endoftext|>."

        result = await StructuralChunking(max_tokens=100).chunk(text, ctx)

        assert len(result.chunks) == 1
        assert "<|endoftext|>" in result.chunks[0].text
