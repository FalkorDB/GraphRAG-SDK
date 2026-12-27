"""Tests for telemetry/tracer.py — Span-based tracing."""

from __future__ import annotations

import asyncio
import contextvars
import threading
import time

import pytest

from graphrag_sdk.telemetry.tracer import Span, Tracer


class TestSpan:
    def test_creation(self):
        s = Span(name="test-op")
        assert s.name == "test-op"
        assert s.end_time is None
        assert s.duration_ms is None

    def test_end(self):
        s = Span(name="op")
        time.sleep(0.01)
        s.end()
        assert s.end_time is not None
        assert s.duration_ms is not None
        assert s.duration_ms > 0

    def test_metadata(self):
        s = Span(name="op", metadata={"key": "value"})
        assert s.metadata["key"] == "value"

    def test_children(self):
        parent = Span(name="parent")
        child = Span(name="child")
        parent.children.append(child)
        assert len(parent.children) == 1

    def test_to_dict(self):
        s = Span(name="test")
        s.end()
        d = s.to_dict()
        assert d["name"] == "test"
        assert "duration_ms" in d
        assert "children" in d
        assert isinstance(d["children"], list)

    def test_to_dict_with_children(self):
        parent = Span(name="parent")
        child = Span(name="child")
        child.end()
        parent.children.append(child)
        parent.end()
        d = parent.to_dict()
        assert len(d["children"]) == 1
        assert d["children"][0]["name"] == "child"


class TestTracer:
    def test_creation(self):
        t = Tracer(service_name="test-svc")
        assert t.service_name == "test-svc"
        assert t.completed_spans == []

    def test_span_context_manager(self):
        t = Tracer()
        with t.span("operation") as s:
            time.sleep(0.01)
        assert len(t.completed_spans) == 1
        assert t.completed_spans[0].name == "operation"
        assert t.completed_spans[0].duration_ms > 0

    def test_nested_spans(self):
        t = Tracer()
        with t.span("outer") as outer:
            with t.span("inner") as inner:
                time.sleep(0.005)
        # Only outer is a root span
        assert len(t.completed_spans) == 1
        assert t.completed_spans[0].name == "outer"
        assert len(t.completed_spans[0].children) == 1
        assert t.completed_spans[0].children[0].name == "inner"

    def test_span_metadata_kwargs(self):
        t = Tracer()
        with t.span("op", key="value", count=3) as s:
            pass
        assert s.metadata["key"] == "value"
        assert s.metadata["count"] == 3

    def test_start_span_manual(self):
        t = Tracer()
        s = t.start_span("manual-op")
        assert s.end_time is None
        s.end()
        assert s in t.completed_spans

    def test_summary(self):
        t = Tracer(service_name="my-service")
        with t.span("op1"):
            with t.span("sub1"):
                pass
        with t.span("op2"):
            pass
        summary = t.summary()
        assert "my-service" in summary
        assert "op1" in summary
        assert "sub1" in summary
        assert "op2" in summary

    def test_reset(self):
        t = Tracer()
        with t.span("something"):
            pass
        assert len(t.completed_spans) == 1
        t.reset()
        assert len(t.completed_spans) == 0

    def test_multiple_root_spans(self):
        t = Tracer()
        with t.span("a"):
            pass
        with t.span("b"):
            pass
        with t.span("c"):
            pass
        assert len(t.completed_spans) == 3

    def test_span_exception_still_records(self):
        t = Tracer()
        with pytest.raises(ValueError):
            with t.span("failing"):
                raise ValueError("oops")
        assert len(t.completed_spans) == 1
        assert t.completed_spans[0].duration_ms is not None

    def test_deeply_nested_spans(self):
        t = Tracer()
        with t.span("L1"):
            with t.span("L2"):
                with t.span("L3"):
                    pass
        root = t.completed_spans[0]
        assert root.name == "L1"
        assert root.children[0].name == "L2"
        assert root.children[0].children[0].name == "L3"


class TestConcurrentTracing:
    """A span's parent is the span of its own thread or task (#472 item 11)."""

    def test_threads_do_not_share_the_active_span(self):
        t = Tracer()
        a_open, b_open, child_done = threading.Event(), threading.Event(), threading.Event()
        errors: list[BaseException] = []

        def open_a() -> None:
            try:
                with t.span("a"):
                    a_open.set()
                    assert b_open.wait(timeout=5)
                    with t.span("a.child"):
                        pass
                    child_done.set()
            except BaseException as exc:  # surfaced by the assertion below
                errors.append(exc)

        def open_b() -> None:
            try:
                with t.span("b"):
                    b_open.set()
                    assert child_done.wait(timeout=5)
            except BaseException as exc:  # surfaced by the assertion below
                errors.append(exc)

        threads = [threading.Thread(target=open_a), threading.Thread(target=open_b)]
        for thread in threads:
            thread.start()
        assert a_open.wait(timeout=5)
        for thread in threads:
            thread.join(timeout=10)
            assert not thread.is_alive()

        assert not errors
        roots = {span.name: span for span in t.completed_spans}
        assert set(roots) == {"a", "b"}
        assert [child.name for child in roots["a"].children] == ["a.child"]
        assert roots["b"].children == []

    async def test_tasks_do_not_share_the_active_span(self):
        t = Tracer()
        b_open = asyncio.Event()

        async def open_a() -> None:
            with t.span("a"):
                await b_open.wait()
                with t.span("a.child"):
                    pass

        async def open_b() -> None:
            with t.span("b"):
                b_open.set()
                await asyncio.sleep(0.01)

        await asyncio.gather(open_a(), open_b())

        roots = {span.name: span for span in t.completed_spans}
        assert set(roots) == {"a", "b"}
        assert [child.name for child in roots["a"].children] == ["a.child"]
        assert roots["b"].children == []

    async def test_span_closed_in_another_task_is_recorded(self):
        t = Tracer()
        cm = t.span("handoff")

        async def open_span() -> None:
            cm.__enter__()

        async def close_span() -> None:
            cm.__exit__(None, None, None)

        await asyncio.create_task(open_span())
        await asyncio.create_task(close_span())

        with t.span("after"):
            pass

        assert [span.name for span in t.completed_spans] == ["handoff", "after"]

    def test_reset_does_not_grow_the_context(self):
        before = len(contextvars.copy_context())
        for _ in range(100):
            Tracer().reset()
        assert len(contextvars.copy_context()) <= before + 1
