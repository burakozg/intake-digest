"""The vault inbox watcher (design §4.3): a bare URL line is enqueued and,
once its note exists, moved out of the queue into the completed note instead
of being rewritten in place — the queue holds only what still needs
attention. Everything else in the queue note is left byte-for-byte.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from intake_digest.config import AcquisitionConfig, VaultConfig
from intake_digest.db import connect
from intake_digest.pipeline.inbox import QUEUE_PLACEHOLDER, poll_inbox
from intake_digest.pipeline.resolve import EnqueueResult
from intake_digest.vault.livesync import VaultUnavailable

VID = "dQw4w9WgXcQ"
NOTE = "13 video-summaries/2026-08-20-a-video.md"
INBOX = "13 video-summaries/_video-queue.md"
COMPLETED = "13 video-summaries/_video-completed.md"


class FakeVault:
    def __init__(self, notes: dict[str, str | None]) -> None:
        self._notes = dict(notes)
        self.writes: list[tuple[str, str]] = []
        self.fail = False

    async def read_note(self, path: str) -> str | None:
        if self.fail:
            raise VaultUnavailable("couch down")
        return self._notes.get(path)

    async def project(
        self, path: str, markdown: str, *, mtime_ms: int, merge: bool, revive: bool = False
    ) -> bool:
        self.writes.append((path, markdown))
        self._notes[path] = markdown
        return True

    def written(self, path: str) -> str | None:
        return self._notes.get(path)


def _cfg() -> tuple[AcquisitionConfig, VaultConfig]:
    return AcquisitionConfig(), VaultConfig(inbox_note=INBOX, completed_note=COMPLETED)


def _seed_video(db: Any, *, note_path: str | None, title: str = "A Video",
    created_at: str = "2026-10-10T08:00:00+00:00",
) -> None:
    db.execute(
        "INSERT INTO items (id, item_key, url, canonical_url, metadata, note_path, "
        "stage_resolve, stage_metadata, created_at, updated_at) "
        "VALUES (?, ?, 'u', 'u', ?, ?, 'done', 'done', ?, ?)",
        (f"youtube:{VID}", VID, json.dumps({"title": title}), note_path, created_at, created_at),
    )
    db.commit()


@pytest.mark.asyncio
async def test_url_with_a_finished_note_moves_to_completed(tmp_path: Path) -> None:
    db = connect(tmp_path / "s.sqlite")
    _seed_video(db, note_path=NOTE, title="Great Talk")
    acq, vcfg = _cfg()
    vault = FakeVault({INBOX: f"# Queue\n\n- https://youtu.be/{VID}\n- watch later\n"})

    changed = await poll_inbox(db, vault, acq, vcfg)  # type: ignore[arg-type]

    assert changed == 1
    queue = vault.written(INBOX)
    assert f"[[{NOTE}|Great Talk]]" not in queue
    assert "- watch later" in queue  # untouched
    assert queue.startswith("# Queue\n")
    assert queue.endswith("\n")  # trailing newline preserved

    completed = vault.written(COMPLETED)
    assert f"- 🎬 [[{NOTE}|Great Talk]]" in completed


@pytest.mark.asyncio
async def test_the_queue_can_end_up_fully_empty(tmp_path: Path) -> None:
    db = connect(tmp_path / "s.sqlite")
    _seed_video(db, note_path=NOTE, title="Great Talk")
    acq, vcfg = _cfg()
    vault = FakeVault({INBOX: f"- https://youtu.be/{VID}\n"})

    await poll_inbox(db, vault, acq, vcfg)  # type: ignore[arg-type]

    assert vault.written(INBOX) == QUEUE_PLACEHOLDER + "\n"


@pytest.mark.asyncio
async def test_url_without_a_note_yet_is_left_alone(tmp_path: Path) -> None:
    db = connect(tmp_path / "s.sqlite")
    _seed_video(db, note_path=None)  # enqueued earlier, not yet written
    acq, vcfg = _cfg()
    vault = FakeVault({INBOX: f"- https://youtu.be/{VID}\n"})

    changed = await poll_inbox(db, vault, acq, vcfg)  # type: ignore[arg-type]

    assert changed == 0
    assert vault.writes == []


@pytest.mark.asyncio
async def test_prose_and_headings_are_untouched(tmp_path: Path) -> None:
    db = connect(tmp_path / "s.sqlite")
    acq, vcfg = _cfg()
    vault = FakeVault({INBOX: "# My queue\n\nSome notes to self.\n\n## Later\n"})

    changed = await poll_inbox(db, vault, acq, vcfg)  # type: ignore[arg-type]

    assert changed == 0
    assert vault.writes == []


@pytest.mark.asyncio
async def test_an_already_linked_line_migrates_out_without_enqueueing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A note written before the queue/completed split existed, or a human's
    own link left in the queue by hand — either way it moves, and it must
    never be treated as a URL to (re-)enqueue."""
    db = connect(tmp_path / "s.sqlite")
    acq, vcfg = _cfg()
    vault = FakeVault({INBOX: f"- [[{NOTE}|Great Talk]]\n"})

    def boom(*_a: Any, **_kw: Any) -> list[EnqueueResult]:
        raise AssertionError("a line that is already a wikilink must not be enqueued")

    monkeypatch.setattr("intake_digest.pipeline.inbox.enqueue", boom)
    changed = await poll_inbox(db, vault, acq, vcfg)  # type: ignore[arg-type]

    assert changed == 1
    assert vault.written(INBOX) == QUEUE_PLACEHOLDER + "\n"
    assert f"[[{NOTE}|Great Talk]]" in vault.written(COMPLETED)


@pytest.mark.asyncio
async def test_a_bracket_in_the_title_does_not_hide_the_wikilink(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real alias in this vault: "... | [un]prompted 2026]]" — a naive
    `\\[\\[[^\\]]+\\]\\]` stops at the inner `]` and never matches the line at
    all, so the video it names would sit in the queue forever."""
    db = connect(tmp_path / "s.sqlite")
    acq, vcfg = _cfg()
    line = "[[13 video-summaries/x.md|A Talk | [un]prompted 2026]]"
    vault = FakeVault({INBOX: line + "\n"})

    def boom(*_a: Any, **_kw: Any) -> list[EnqueueResult]:
        raise AssertionError("a line that is already a wikilink must not be enqueued")

    monkeypatch.setattr("intake_digest.pipeline.inbox.enqueue", boom)
    changed = await poll_inbox(db, vault, acq, vcfg)  # type: ignore[arg-type]

    assert changed == 1
    assert vault.written(INBOX) == QUEUE_PLACEHOLDER + "\n"
    assert line in vault.written(COMPLETED)


@pytest.mark.asyncio
async def test_completed_note_is_appended_to_not_overwritten(tmp_path: Path) -> None:
    db = connect(tmp_path / "s.sqlite")
    _seed_video(db, note_path=NOTE, title="Second Video")
    acq, vcfg = _cfg()
    vault = FakeVault(
        {
            INBOX: f"- https://youtu.be/{VID}\n",
            COMPLETED: "- [[13 video-summaries/older.md|Older Video]]\n",
        }
    )

    await poll_inbox(db, vault, acq, vcfg)  # type: ignore[arg-type]

    completed = vault.written(COMPLETED)
    assert "[[13 video-summaries/older.md|Older Video]]" in completed
    assert f"[[{NOTE}|Second Video]]" in completed
    assert completed.index("## 2026-10-10") < completed.index("Second")
    assert completed.index("Second") < completed.index("## Older") < completed.index("Older Video")


@pytest.mark.asyncio
async def test_completed_is_grouped_by_request_day_newest_first(tmp_path: Path) -> None:
    db = connect(tmp_path / "s.sqlite")
    _seed_video(db, note_path=NOTE, title="New", created_at="2026-10-10T08:00:00+00:00")
    acq, vcfg = _cfg()
    vault = FakeVault(
        {
            INBOX: f"- https://youtu.be/{VID}\n",
            COMPLETED: "## 2026-10-01\n- [[a.md|A]]\n\n## Older\n- [[b.md|B]]\n",
        }
    )

    await poll_inbox(db, vault, acq, vcfg)  # type: ignore[arg-type]

    completed = vault.written(COMPLETED)
    order = ["## 2026-10-10", "|New]]", "## 2026-10-01", "[[a.md|A]]", "## Older", "[[b.md|B]]"]
    assert [completed.index(x) for x in order] == sorted(completed.index(x) for x in order)


@pytest.mark.asyncio
async def test_missing_or_empty_queue_is_restored_with_a_placeholder(
    tmp_path: Path,
) -> None:
    db = connect(tmp_path / "s.sqlite")
    acq, vcfg = _cfg()
    for initial in ({}, {INBOX: ""}):
        vault = FakeVault(dict(initial))
        assert await poll_inbox(db, vault, acq, vcfg) == 0  # type: ignore[arg-type]
        assert vault.written(INBOX) == QUEUE_PLACEHOLDER + "\n"


@pytest.mark.asyncio
async def test_emptied_queue_keeps_a_line_so_it_is_never_zero_bytes(tmp_path: Path) -> None:
    db = connect(tmp_path / "s.sqlite")
    _seed_video(db, note_path=NOTE)
    acq, vcfg = _cfg()
    vault = FakeVault({INBOX: f"- https://youtu.be/{VID}\n"})

    await poll_inbox(db, vault, acq, vcfg)  # type: ignore[arg-type]

    assert vault.written(INBOX) == QUEUE_PLACEHOLDER + "\n"


@pytest.mark.asyncio
async def test_older_completed_lines_are_dated_from_the_database(tmp_path: Path) -> None:
    db = connect(tmp_path / "s.sqlite")
    _seed_video(db, note_path=NOTE, title="Known", created_at="2026-09-02T20:00:00+00:00")
    acq, vcfg = _cfg()
    vault = FakeVault(
        {
            INBOX: f"- {QUEUE_PLACEHOLDER}\n- see https://example.com/not-a-video\n",
            COMPLETED: f"- [[{NOTE}|Known]]\n- [[13 video-summaries/unknown.md|Unknown]]\n",
        }
    )
    # force a rewrite of the completed note via a finished wikilink in the queue
    vault._notes[INBOX] += "- [[13 video-summaries/zzz.md|Z]]\n"

    await poll_inbox(db, vault, acq, vcfg)  # type: ignore[arg-type]

    completed = vault.written(COMPLETED)
    assert completed.index("## 2026-09-02") < completed.index("|Known]]")
    assert completed.index("|Known]]") < completed.index("## Older") < completed.index("|Unknown]]")


@pytest.mark.asyncio
async def test_unreachable_vault_is_a_noop(tmp_path: Path) -> None:
    db = connect(tmp_path / "s.sqlite")
    acq, vcfg = _cfg()
    vault = FakeVault({INBOX: "- x"})
    vault.fail = True
    assert await poll_inbox(db, vault, acq, vcfg) == 0  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_playlist_line_expands_to_one_bullet_per_note_in_completed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = connect(tmp_path / "s.sqlite")
    for i, vid in enumerate(("aaa", "bbb")):
        db.execute(
            "INSERT INTO items (id, item_key, url, canonical_url, metadata, note_path, "
            "stage_resolve, stage_metadata, created_at, updated_at) "
            "VALUES (?, ?, 'u', 'u', ?, ?, 'done', 'done', 'now', 'now')",
            (f"youtube:{vid}", vid, json.dumps({"title": f"Vid {i}"}), f"13 video-summaries/{vid}.md"),
        )
    db.commit()
    acq, vcfg = _cfg()
    vault = FakeVault({INBOX: "- https://www.youtube.com/playlist?list=PLxxx\n"})

    def fake_enqueue(*_a: Any, **_kw: Any) -> list[EnqueueResult]:
        return [
            EnqueueResult(video_id="aaa", job_id="j1", status="created"),
            EnqueueResult(video_id="bbb", job_id="j2", status="created"),
        ]

    monkeypatch.setattr("intake_digest.pipeline.inbox.enqueue", fake_enqueue)
    changed = await poll_inbox(db, vault, acq, vcfg)  # type: ignore[arg-type]

    assert changed == 1
    assert vault.written(INBOX) == QUEUE_PLACEHOLDER + "\n"
    completed = vault.written(COMPLETED)
    assert "- 🎬 [[13 video-summaries/aaa.md|Vid 0]]" in completed
    assert "- 🎬 [[13 video-summaries/bbb.md|Vid 1]]" in completed


@pytest.mark.asyncio
async def test_indentation_and_bullet_style_are_preserved(tmp_path: Path) -> None:
    db = connect(tmp_path / "s.sqlite")
    _seed_video(db, note_path=NOTE, title="T")
    acq, vcfg = _cfg()
    vault = FakeVault({INBOX: f"  * https://youtu.be/{VID}\n"})

    await poll_inbox(db, vault, acq, vcfg)  # type: ignore[arg-type]

    assert "\n  * 🎬 [[" in vault.written(COMPLETED)


def _seed_upload(db: Any, *, note_path: str | None = "15 PDFs/a.md") -> None:
    db.execute(
        "INSERT INTO items (id, kind, item_key, url, canonical_url, metadata, note_path, "
        "origin, stage_resolve, stage_metadata, stage_write, created_at, updated_at) "
        "VALUES ('pdf:abc', 'pdf', 'abc', 'u', 'u', ?, ?, 'upload', 'done', 'done', 'done', "
        "'2026-10-18T10:43:00+00:00', '2026-10-18T10:43:00+00:00')",
        (json.dumps({"title": "A Paper"}), note_path),
    )
    db.commit()


@pytest.mark.asyncio
async def test_an_uploaded_pdf_is_logged_in_completed_once(tmp_path: Path) -> None:
    db = connect(tmp_path / "s.sqlite")
    _seed_upload(db)
    acq, vcfg = _cfg()
    vault = FakeVault({INBOX: "x\n"})

    await poll_inbox(db, vault, acq, vcfg)  # type: ignore[arg-type]
    completed = vault.written(COMPLETED)
    assert completed is not None
    assert "## 2026-10-18" in completed
    assert "[[15 PDFs/a.md|A Paper]]" in completed

    # Logged once: deleting the line by hand is respected on later polls.
    vault.writes.clear()
    vault._notes[COMPLETED] = "## Older\n"
    await poll_inbox(db, vault, acq, vcfg)  # type: ignore[arg-type]
    assert vault.written(COMPLETED) == "## Older\n"
    assert not vault.writes


@pytest.mark.asyncio
async def test_an_upload_without_a_note_yet_is_not_logged(tmp_path: Path) -> None:
    db = connect(tmp_path / "s.sqlite")
    _seed_upload(db, note_path=None)
    acq, vcfg = _cfg()
    vault = FakeVault({INBOX: "x\n"})

    await poll_inbox(db, vault, acq, vcfg)  # type: ignore[arg-type]

    assert vault.written(COMPLETED) is None


@pytest.mark.asyncio
async def test_a_legacy_completed_note_is_folded_in_then_pointed_at_the_new_one(
    tmp_path: Path,
) -> None:
    db = connect(tmp_path / "s.sqlite")
    legacy = COMPLETED
    new = "00 intake/_intake_completed.md"
    vcfg = VaultConfig(inbox_note=INBOX, completed_note=new, legacy_completed_notes=[legacy])
    vault = FakeVault(
        {
            INBOX: "x\n",
            new: "## 2026-10-15\n[[new.md|New]]\n",
            legacy: "## 2026-10-15\n[[old.md|Old]]\n\n## 2026-10-01\n[[older.md|Older]]\n",
        }
    )

    await poll_inbox(db, vault, AcquisitionConfig(), vcfg)  # type: ignore[arg-type]

    completed = vault.written(new)
    assert completed is not None
    day = completed.split("## 2026-10-15\n")[1].split("\n\n")[0]
    assert "[[new.md|New]]" in day and "[[old.md|Old]]" in day
    assert "## 2026-10-01\n[[older.md|Older]]" in completed
    assert vault.written(legacy) == "Moved to [[00 intake/_intake_completed]].\n"

    # Idempotent: the pointer is not folded back in.
    before = vault.written(new)
    vault.writes.clear()
    await poll_inbox(db, vault, AcquisitionConfig(), vcfg)  # type: ignore[arg-type]
    assert vault.written(new) == before
    assert not vault.writes


@pytest.mark.asyncio
async def test_completed_lines_are_marked_by_kind_and_old_ones_are_relabelled(
    tmp_path: Path,
) -> None:
    db = connect(tmp_path / "s.sqlite")
    acq, vcfg = _cfg()
    vault = FakeVault(
        {
            INBOX: "x\n",
            COMPLETED: "## 2026-10-15\n[[13 video-summaries/v.md|V]]\n- [[15 PDFs/p.md|P]]\n"
            "🎬 [[13 video-summaries/w.md|W]]\n[[other/x.md|X]]\n",
        }
    )

    await poll_inbox(db, vault, acq, vcfg)  # type: ignore[arg-type]

    assert vault.written(COMPLETED) == (
        "## 2026-10-15\n🎬 [[13 video-summaries/v.md|V]]\n- 📄 [[15 PDFs/p.md|P]]\n"
        "🎬 [[13 video-summaries/w.md|W]]\n[[other/x.md|X]]\n"
    )
    vault.writes.clear()
    await poll_inbox(db, vault, acq, vcfg)  # type: ignore[arg-type]
    assert not vault.writes  # settled: nothing rewritten on the next poll


@pytest.mark.asyncio
async def test_pdf_lines_are_titled_from_the_document_not_the_filename(tmp_path: Path) -> None:
    db = connect(tmp_path / "s.sqlite")
    _seed_upload(db)
    db.execute(
        "UPDATE items SET digest = ? WHERE id = 'pdf:abc'",
        (json.dumps({"title": "Agents [Draft] | A Survey"}),),
    )
    db.commit()
    acq, vcfg = _cfg()
    vault = FakeVault(
        {INBOX: "x\n", COMPLETED: "## 2026-10-18\n📄 [[15 PDFs/a.md|A Paper]]\n"}
    )
    db.execute("INSERT INTO meta (key, value) VALUES ('completed_logged:pdf:abc', '1')")
    db.commit()

    await poll_inbox(db, vault, acq, vcfg)  # type: ignore[arg-type]

    assert vault.written(COMPLETED) == (
        "## 2026-10-18\n📄 [[15 PDFs/a.md|Agents (Draft) - A Survey]]\n"
    )
    # A link text typed by a human is not replaced.
    vault._notes[COMPLETED] = "## 2026-10-18\n📄 [[15 PDFs/a.md|my name for it]]\n"
    vault.writes.clear()
    await poll_inbox(db, vault, acq, vcfg)  # type: ignore[arg-type]
    assert not vault.writes


@pytest.mark.asyncio
async def test_entries_carry_their_tldr_which_stays_with_them(tmp_path: Path) -> None:
    db = connect(tmp_path / "s.sqlite")
    _seed_upload(db)
    _seed_video(db, note_path=NOTE)
    db.execute(
        "UPDATE items SET digest = ? WHERE id = 'pdf:abc'",
        (json.dumps({"tldr": "First line.\nSee [[elsewhere]]."}),),
    )
    db.execute(
        "UPDATE items SET digest = ? WHERE item_key = ?",
        (json.dumps({"tldr": "About a video."}), VID),
    )
    db.commit()
    acq, vcfg = _cfg()
    # Both under Older, so the pass that adds the upload also re-dates the video.
    vault = FakeVault(
        {INBOX: "x\n", COMPLETED: f"## Older\n- [[{NOTE}|V]]\n[[other/x.md|X]]\n"}
    )

    await poll_inbox(db, vault, acq, vcfg)  # type: ignore[arg-type]

    expected = (
        "## 2026-10-18\n📄 [[15 PDFs/a.md|A Paper]]\n> First line. See [elsewhere].\n\n"
        f"## 2026-10-10\n- 🎬 [[{NOTE}|V]]\n  > About a video.\n\n"
        "## Older\n[[other/x.md|X]]\n"
    )
    assert vault.written(COMPLETED) == expected
    vault.writes.clear()
    await poll_inbox(db, vault, acq, vcfg)  # type: ignore[arg-type]
    assert not vault.writes

    # Two entries on one day: a blank line ends the quote, and a new
    # regrouping keeps each quote under its own link.
    from intake_digest.pipeline.inbox import _group_completed

    text = _group_completed(db, expected, [("📄 [[15 PDFs/a.md|Again]]", "2026-10-10")])
    assert (
        f"- 🎬 [[{NOTE}|V]]\n  > About a video.\n\n"
        "📄 [[15 PDFs/a.md|Again]]\n> First line. See [elsewhere].\n"
    ) in text
    assert _group_completed(db, text, []) == text
