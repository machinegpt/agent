# Copyright 2026 JINX Enterprise Team. All Rights Reserved.
# SPDX-License-Identifier: LicenseRef-JINX-EULA
# See LICENSE.md at the repository root. Installed projects receive the license files in .agent/.

"""Git-backed round snapshots and portable ``git am`` patch artifacts.

This module owns the observation and attribution of project-tree changes. It is
separate from the mail transport and session inbox/outbox lifecycle.
"""

from __future__ import annotations

import email.utils
import hashlib
import os
import re
import secrets
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from . import errors, prompts
from .config import (
    GIT_COMMAND_TIMEOUT_S, MAIL_BLOB_MAX_BYTES, MAIL_ROUND_MBOX_MAX_BYTES,
    MAIL_SEEN_CAP, MAX_RECORDED_TOUCHES, MAX_SUMMARY, PROTOCOL,
)
from .fileops import read_bytes
from .mail_fs import _is_regular_file, _read_mail_bytes, _unlink, atomic_write
from .mail_protocol import InvalidMail, MailError, check_relpath, dump_yaml, load_yaml, sha256_hex, utc_iso
from .pathutil import is_link_or_reparse_point

Entry = Optional[Tuple[str, str]]  # (mode, blob id) of a file; None means absent.

# --------------------------------------------------------------------------- git helpers
def _git(repo: "str | Path", *args: str, env: Optional[Dict[str, str]] = None,
         check: bool = True, input: Optional[bytes] = None) -> subprocess.CompletedProcess:
    # core.autocrlf=false: the bytes of a diff are those of the files, whatever the checkout settings of the platform.
    # GIT_DIFF_OPTS (a person's `-u0` in their shell profile, say) is dropped for the same reason as diff.* settings
    # are overridden in round_diff: what a round records must not depend on whose machine it ran on.
    merged_env = {k: v for k, v in {**os.environ, **(env or {})}.items() if k != "GIT_DIFF_OPTS"}
    try:
        r = subprocess.run(["git", "-C", str(repo), "-c", "core.autocrlf=false", *args],
                           capture_output=True, env=merged_env, input=input,
                           timeout=GIT_COMMAND_TIMEOUT_S)
    except subprocess.TimeoutExpired as exc:
        raise MailError(errors.ERROR_MESSAGES['mail.git_command_timed_out_after_timeout_s_command'].format(timeout=GIT_COMMAND_TIMEOUT_S, command=' '.join(args[:3]))) from exc
    if check and r.returncode != 0:
        raise MailError(prompts.MAIL_GIT_COMMAND_FAILED.format(
            command=" ".join(args[:3]), error=r.stderr.decode(errors="replace").strip()[:300]
        ))
    return r



# --------------------------------------------------------------------------- round files: .mbox + .yaml
# A round that changed files leaves two files in the session's rounds/ folder, written together when the round
# closes. NNNN.mbox is the change, as one mail message in the layout `git format-patch` makes: `git am` applies it
# and makes a commit of it (subject: what the round tried, trailers: the session, the round and the flags below).
# NNNN.yaml is its record: where the change starts and ends (tree ids), the commit the project was at when the round
# began, a checksum of the .mbox, the files, and what the model said about the round. Beyond the summary, which both
# name, they do not repeat each other. A round that changed files but could not be written leaves a .yaml with
# ``failed`` and no .mbox (``write_failed_round``), so that the export can name it.
# Several of them concatenated are one mbox, which is what `jinx.py --export` makes (export.py).
FLAGS = ("shell_unattributed", "includes_unrecorded", "shell_unrecorded")   # see Round
_AUTHOR = "JINX"
# `git am` takes off a leading "Re:" and any leading [bracket] of a subject, and a leading colon or space:
_SUBJECT_UNSAFE = re.compile(r"^(?:\s|:|\[|re:)", re.I)


def checksum(data: bytes) -> str:
    """sha256 of a file's content with every line ending made ``\\n``.

    A round file that was opened and saved again by something that converts line endings (a Windows editor,
    a mail client) is still the round its record describes. One whose text changed is not. What is stored is
    never converted: the patch of a file with CRLF line endings has to keep them to apply to it.
    """
    return sha256_hex(data.replace(b"\r\n", b"\n").replace(b"\r", b"\n"))


# The format of a round's diff is fixed here, not left to the settings of whoever runs JINX: `diff.noprefix` would
# drop the a/ and b/ that `git apply` strips, `diff.context=0` would leave nothing for a 3-way merge to hold on to,
# and a textconv filter of .gitattributes would put the converted text of a file into the patch instead of the file.
_STAT_FORMAT = ("--no-color", "--no-ext-diff", "--no-textconv", "-M")       # (-U<n> would make --stat print the patch too)
_DIFF_FORMAT = (*_STAT_FORMAT, "--src-prefix=a/", "--dst-prefix=b/", "-U3")


def round_diff(repo: "str | Path", t0: str, t1: str) -> Tuple[bytes, bytes, List[str]]:
    """The git diff from tree ``t0`` to tree ``t1``, a diffstat of it, and the paths it touches (both sides of a rename)."""
    diff = _git(repo, "diff", "--binary", *_DIFF_FORMAT, t0, t1).stdout
    stat = _git(repo, "diff", "--stat=72,72", *_STAT_FORMAT, t0, t1).stdout
    names = _git(repo, "diff", "--name-only", "--no-renames", "-z", t0, t1).stdout
    return diff, stat, [n.decode("utf-8", "replace") for n in names.split(b"\0") if n]


_SURROGATES = re.compile("[\ud800-\udfff]")
_CONTROL = re.compile("[\x00-\x1f\x7f]")


def clean_text(value: Any) -> Any:
    """``value`` with every lone surrogate made U+FFFD, inside strings, lists and dicts.

    What a model writes can hold one (an escaped Unicode sequence such as "\\ud83d" with no second half decodes to it), and it
    cannot be written as UTF-8: a round whose summary had one would not be recorded at all.
    """
    if isinstance(value, str):
        return _SURROGATES.sub("\ufffd", value)
    if isinstance(value, (list, tuple)):
        return [clean_text(v) for v in value]
    if isinstance(value, dict):
        return {clean_text(k): clean_text(v) for k, v in value.items()}
    return value


def _flag_text(value: Any) -> str:
    items = value if isinstance(value, (list, tuple)) else [value]
    return " ".join(", ".join(str(x) for x in items).split())


def make_round_mbox(sid: str, n: int, summary: str, closed: float, tree: str, diff: bytes, stat: bytes,
                    flags: Optional[Dict[str, Any]] = None) -> bytes:
    """One round as a mail message that `git am` applies: subject, trailers, diffstat, then the diff itself."""
    subject = _CONTROL.sub("", " ".join(clean_text(summary).split()))[:MAX_SUMMARY]
    if not subject or _SUBJECT_UNSAFE.match(subject):
        subject = f"JINX session {sid}, round {n}" + (f": {subject}" if subject else "")
    trailers = [("Jinx-Session", sid), ("Jinx-Round", str(n))]
    for key in FLAGS:
        if (flags or {}).get(key):
            trailers.append(("Jinx-" + "-".join(w.capitalize() for w in key.split("_")), _flag_text(flags[key])))
    date = email.utils.format_datetime(datetime.fromtimestamp(closed, timezone.utc))
    head = (f"From {tree} Mon Sep 17 00:00:00 2001\n"          # the line format-patch starts a message with
            f"From: {_AUTHOR} <{sid}@jinx.invalid>\n"
            f"Date: {date}\n"
            f"Subject: [PATCH] {subject}\n"
            "MIME-Version: 1.0\n"
            "Content-Type: text/plain; charset=UTF-8\n"
            "Content-Transfer-Encoding: 8bit\n"
            "\n"
            + "".join(f"{k}: {v}\n" for k, v in trailers)
            + "---\n")
    return clean_text(head).encode("utf-8") + stat + b"\n" + diff


def split_mbox(data: bytes) -> Tuple[Dict[str, str], bytes]:
    """(header fields, git diff) of a round's .mbox. The diff is the exact bytes of the file, b'' if it holds none."""
    end = data.find(b"\n\n")
    fields: Dict[str, str] = {}
    for line in (data if end < 0 else data[:end]).decode("utf-8", "replace").splitlines():
        key, sep, value = line.partition(":")
        if sep and not line.startswith(("From ", " ", "\t")):
            fields.setdefault(key.strip().lower(), value.strip())
    pos = 0 if data.startswith(b"diff --git ") else data.find(b"\ndiff --git ")
    return fields, (b"" if pos < 0 else data[pos + 1 if pos else 0:])


def read_record(path: "str | Path") -> Dict[str, Any]:
    """The .yaml record of a round, or {} when it is missing or cannot be read."""
    try:
        target = Path(path)
        if is_link_or_reparse_point(target) or not _is_regular_file(target):
            return {}
        data = load_yaml(read_bytes(target, 1_000_000), limit=1_000_000)
    except (OSError, ValueError, InvalidMail):
        return {}
    return data if isinstance(data, dict) else {}


def head_commit(repo: "str | Path") -> Optional[str]:
    """The commit HEAD points at, None when there is none (a repository without a commit yet)."""
    r = _git(repo, "rev-parse", "--verify", "-q", "HEAD", check=False)
    out = r.stdout.decode().strip() if r.returncode == 0 else ""
    return out or None


def write_round(session: "Session", repo: "str | Path", n: int, summary: str, t0: str, t1: str,
                flags: Optional[Dict[str, Any]] = None, evidence: Optional[Dict[str, Any]] = None,
                head: Optional[str] = None) -> Path:
    """Write rounds/NNNN.mbox and rounds/NNNN.yaml for the change from tree ``t0`` to tree ``t1``. Returns the .mbox.

    ``head`` is the commit the project was at when the round began (a round can commit. HEAD as it is now would
    then already hold the change), "" when there was none. None means "not known", and the commit HEAD is at now is
    taken. The .mbox goes first and the .yaml last: a record is only there once the file it describes is.
    """
    diff, stat, touches = round_diff(repo, t0, t1)
    closed = time.time()
    summary = clean_text(summary)
    mbox = make_round_mbox(session.sid, n, summary, closed, t1, diff, stat, flags)
    if len(mbox) > MAIL_ROUND_MBOX_MAX_BYTES:
        raise MailError(errors.ERROR_MESSAGES['mail.round_mbox_exceeds_max_bytes'].format(
            size=len(mbox), limit=MAIL_ROUND_MBOX_MAX_BYTES,
        ))
    record: Dict[str, Any] = {
        "jinx": PROTOCOL, "kind": "round", "session": session.sid, "round": n, "closed": round(closed, 3),
        "summary": " ".join(summary.split())[:MAX_SUMMARY], "patch": f"{n:04d}.mbox",
        "sha256": checksum(mbox), "size": len(mbox), "base": t0, "tree": t1, "touches": touches[:MAX_RECORDED_TOUCHES]}
    head = head_commit(repo) if head is None else head
    if head:
        record["head"] = head                                 # the commit the round began at: a checkout to apply it on
    record.update({k: v for k, v in (flags or {}).items() if v})
    if evidence:
        record["evidence"] = evidence
    out = session.rounds / f"{n:04d}.mbox"
    atomic_write(out, mbox)
    atomic_write(out.with_suffix(".yaml"), dump_yaml(clean_text(record)))
    return out


def write_failed_round(session: "Session", n: int, why: Any, touches: Iterable[str] = ()) -> None:
    """Leave a note that round ``n`` changed files but could not be recorded: a .yaml with no .mbox.

    ``jinx.py --export`` reports such a round as left out, with the reason, instead of silently passing over
    the work. Best effort: the failure being reported may be one that stops this from being written too.
    """
    try:
        if (session.rounds / f"{n:04d}.mbox").exists():
            return                                   # the change itself was written: it is the round that counts
        record = {"jinx": PROTOCOL, "kind": "round", "session": session.sid, "round": n,
                  "closed": round(time.time(), 3), "failed": " ".join(str(why).split())[:300],
                  "touches": sorted(touches)[:MAX_RECORDED_TOUCHES]}
        atomic_write(session.rounds / f"{n:04d}.yaml", dump_yaml(clean_text(record)))
    except (OSError, ValueError, MailError):
        pass


# --------------------------------------------------------------------------- rounds: observational snapshots
def _file_mode(p: Path) -> str:
    return "100755" if os.access(p, os.X_OK) else "100644"


def _blob_id(data: bytes) -> str:
    """The id git gives a file with this content (``git hash-object --no-filters``), computed without git."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def blob_entry(repo: "str | Path", rel: str, *, store: bool = True) -> Optional[Tuple[str, str]]:
    """(mode, blob id) of a working-tree file. None if absent.

    ``store=True`` also writes the blob into git's object database, which a patch needs later,
    when the file will have changed. A plain observational read passes ``store=False``:
    the id is computed without git and nothing is added to the repository.

    A symbolic link is recorded the way git records it: mode 120000, the blob being the path the
    link holds. The link is never followed (``hash-object -- rel`` would hash what it points to), and
    one treated as absent was dropped from a round's patch, or showed as deleted when it was
    only re-pointed.
    """
    full = Path(repo) / rel
    if full.is_symlink():
        try:
            target = os.fsencode(os.readlink(full))
        except OSError:
            return None
        if not store:
            return "120000", _blob_id(target)
        blob = _git(repo, "hash-object", "-w", "--no-filters", "--stdin", input=target).stdout.decode().strip()
        return "120000", blob
    if not full.is_file():
        return None
    if not store:
        try:
            data = read_bytes(full, MAIL_BLOB_MAX_BYTES)
            return _file_mode(full), _blob_id(data)
        except (OSError, ValueError):
            return None
    blob = _git(repo, "hash-object", "-w", "--no-filters", "--", rel).stdout.decode().strip()
    return _file_mode(full), blob


def blob_bytes(repo: "str | Path", blob_id: str, limit: int = MAIL_BLOB_MAX_BYTES) -> Optional[bytes]:
    """The content of a stored blob. None when it is missing or larger than ``limit`` bytes."""
    size = _git(repo, "cat-file", "-s", blob_id, check=False)
    if size.returncode != 0 or not size.stdout.strip().isdigit() or int(size.stdout) > limit:
        return None
    r = _git(repo, "cat-file", "blob", blob_id, check=False)
    return r.stdout if r.returncode == 0 else None


def is_git_root(repo: "str | Path") -> bool:
    """True when ``repo`` is itself the top of a git working tree, so file paths and tree paths agree."""
    try:
        r = _git(repo, "rev-parse", "--show-toplevel", check=False)
        return r.returncode == 0 and Path(r.stdout.decode().strip()).resolve() == Path(repo).resolve()
    except (OSError, MailError):
        return False


Entry = Optional[Tuple[str, str]]          # (mode, blob id) of a file. None when it does not exist


def head_entry(repo: "str | Path", rel: str) -> Entry:
    """(mode, blob id) of a file as committed in HEAD. None if it is not tracked there (or there is no HEAD)."""
    r = _git(repo, "ls-tree", "-z", "HEAD", "--", rel, check=False)
    if r.returncode != 0 or not r.stdout:
        return None
    meta, _, _name = r.stdout.decode("utf-8", "replace").partition("\t")
    parts = meta.split()
    return (parts[0], parts[2]) if len(parts) == 3 and parts[1] == "blob" else None


def dirty_files(repo: "str | Path", skip: Sequence[str] = (), *, store: bool = True) -> Dict[str, Entry]:
    """Every file that differs from HEAD (modified, added, deleted, or new and not ignored), with its state.

    A deleted file maps to None. ``skip`` lists path prefixes that belong to JINX itself and are never
    reported. With ``store`` the blobs are also written into git's object database, so that a patch can
    later name the state of a file that has since changed.
    """
    r = _git(repo, "status", "--porcelain=v1", "-z", "--untracked-files=all", "--no-renames", check=False)
    if r.returncode != 0:
        raise MailError(prompts.MAIL_GIT_STATUS_FAILED.format(error=r.stderr.decode(errors="replace").strip()[:200]))
    out: Dict[str, Entry] = {}
    for rec in r.stdout.split(b"\0"):
        if len(rec) < 4:
            continue
        rel = rec[3:].decode("utf-8", "replace")
        if any(rel == s.rstrip("/") or rel.startswith(s) for s in skip):
            continue
        out[rel] = blob_entry(repo, rel, store=store)
    return out


def tree_from_entries(repo: "str | Path", tmp_dir: "str | Path",
                      entries: Dict[str, Optional[Tuple[str, str]]]) -> str:
    """A git tree holding exactly these files (absent ones are simply left out)."""
    tmp_index = Path(tmp_dir) / f"index.{os.getpid()}.{secrets.token_hex(3)}"
    env = {**os.environ, "GIT_INDEX_FILE": str(tmp_index)}
    records = b"".join(f"{e[0]} {e[1]}\t{path}\0".encode("utf-8") for path, e in sorted(entries.items()) if e)
    try:
        try:
            r = subprocess.run(["git", "-C", str(repo), "update-index", "-z", "--index-info"], input=records,
                               env=env, capture_output=True, timeout=GIT_COMMAND_TIMEOUT_S)
        except subprocess.TimeoutExpired as exc:
            raise MailError(errors.ERROR_MESSAGES['mail.git_update_index_timed_out_after_timeout_s'].format(timeout=GIT_COMMAND_TIMEOUT_S)) from exc
        if r.returncode != 0:
            raise MailError(prompts.MAIL_GIT_UPDATE_INDEX_FAILED.format(error=r.stderr.decode(errors="replace").strip()[:300]))
        return _git(repo, "write-tree", env=env).stdout.decode().strip()
    finally:
        _unlink(tmp_index)


_NO_HEAD = object()             # Round.adopt(): "start from the state before the command", not from the committed one


class Round:
    """One round of code work, recorded as a .mbox patch and a .yaml summary.

    Before/after snapshots attribute changes to the current round on a best-effort basis.
    Concurrent edits can make a patch ambiguous, but this bookkeeping never locks a
    project file or controls whether an editor operation is allowed.
    """

    SEEN_CAP = MAIL_SEEN_CAP       # paths remembered across rounds, oldest are forgotten first

    def __init__(self, session: Session, repo: "str | Path", tmp_dir: "str | Path"):
        self.s, self.repo, self.tmp = session, Path(repo), Path(tmp_dir)
        self.file = session.dir / "round.yaml"
        data: Dict[str, Any] = {}
        if self.file.exists():
            try:
                data = load_yaml(_read_mail_bytes(self.file)) or {}
            except (OSError, InvalidMail):
                data = {}
        self.base: Dict[str, Optional[List[str]]] = dict(data.get("base") or {})
        self.seen: Dict[str, Optional[str]] = dict(data.get("seen") or {})   # path -> blob id the model last read
        self.notes: Dict[str, Any] = dict(data.get("notes") or {})          # the flags of this round's files (see FLAGS)
        self.watch: bool = bool(data.get("watch", True))                    # attribute shell changes (see sessions.py)
        raw_shell_generation = data.get("shell_write_generation", 0)
        self.shell_write_generation: int = (
            raw_shell_generation
            if isinstance(raw_shell_generation, int)
            and not isinstance(raw_shell_generation, bool)
            and raw_shell_generation >= 0
            else 0
        )
        # While a batch with a shell command is out with the editor: when it began, what the tree looked like,
        # and the script (sessions.before_batch). Private to this session. The others only see ``shell`` on its card.
        self.shell: Optional[Dict[str, Any]] = data["shell"] if isinstance(data.get("shell"), dict) else None
        self.started: str = data.get("started") or utc_iso()
        # The commit the project was at when this round began (see begin): what a round's files say it applies to.
        # None means not noted yet, while "" means noted with no commit yet.
        self.head: Optional[str] = data["head"] if isinstance(data.get("head"), str) else None
        # Round patches need the project root to be a git repository. Without it,
        # snapshots are skipped and no .mbox is produced.
        self.git: bool = is_git_root(self.repo)
        self.last_touched: List[str] = []        # the files the round closed last changed (set by close())

    def _save(self) -> None:
        data: Dict[str, Any] = {"started": self.started, "base": self.base, "seen": self.seen,
                                "notes": self.notes, "watch": self.watch,
                                "shell_write_generation": self.shell_write_generation}
        if self.head is not None:
            data["head"] = self.head
        if self.shell:
            data["shell"] = self.shell
        atomic_write(self.file, dump_yaml(data))

    def begin(self) -> None:
        """Note the commit the project is at, if this round has not yet: call before the round first touches the tree.

        A round can commit (the editor runs ``git commit``): HEAD when the round closes would then already hold the
        round's own change, and the series would look as if it had been applied. Calling it again does nothing until
        ``close`` has ended the round.
        """
        if self.git and self.head is None and not self.base:
            self.head = head_commit(self.repo) or ""

    def _see(self, p: str, blob: Optional[str]) -> None:
        self.seen.pop(p, None)                     # re-insert at the end: the dict is ordered by recency
        self.seen[p] = blob
        while len(self.seen) > self.SEEN_CAP:
            self.seen.pop(next(iter(self.seen)))

    def note_read(self, path: str) -> None:
        """Call when the model's file_read of a path is dispatched: this is the version it will see."""
        p = check_relpath(path)
        e = blob_entry(self.repo, p, store=False)
        self._see(p, e[1] if e else None)
        self._save()

    def _note_unrecorded(self, p: str) -> None:
        lst = list(self.notes.get("includes_unrecorded") or [])
        if p not in lst:
            self.notes["includes_unrecorded"] = sorted(lst + [p])[:20]

    def adopt(self, path: str, before: Entry, head: Any = _NO_HEAD) -> str:
        """Record a file changed by a completed shell command. This never controls file access.

        ``before`` is the observed pre-command state. During overlapping shell activity,
        ``head`` can provide a conservative baseline so another worker's unrecorded edits
        are not silently attributed to this round. Ambiguity affects patch attribution only.
        """
        p = check_relpath(path)
        self.begin()
        pre = before
        baseline = before
        known = head is not _NO_HEAD and self.git
        if known:
            baseline = tuple(head) if head else None
            if (tuple(pre) if pre else None) != baseline:
                self._note_unrecorded(p)
        e = blob_entry(self.repo, p, store=False)
        if p not in self.base and (tuple(baseline) if baseline else None) == (tuple(e) if e else None):
            return "same"
        if p not in self.base:
            self.base[p] = list(baseline) if baseline else None
        self._see(p, e[1] if e else None)
        self._save()
        return "adopted"

    def close(self, n: int, summary: str = "", evidence: Optional[Dict[str, Any]] = None) -> Optional[Path]:
        """Write the round patch and summary, then clear the local snapshots.

        ``evidence`` is what the model said about the round. Failure leaves a note for
        ``jinx.py --export``. No project-file locks need releasing.
        """
        after: Dict[str, Entry] = {}
        out: Optional[Path] = None
        try:
            after = {p: blob_entry(self.repo, p, store=self.git) for p in self.base}
            self.last_touched = sorted(p for p, e in self.base.items() if (tuple(e) if e else None) != after[p])
            if self.git and self.base:
                before = {p: (tuple(e) if e else None) for p, e in self.base.items()}
                t0 = tree_from_entries(self.repo, self.tmp, before)
                t1 = tree_from_entries(self.repo, self.tmp, after)
                if t0 != t1:
                    flags = dict(self.notes)
                    out = write_round(self.s, self.repo, n, summary, t0, t1, flags, evidence, head=self.head)
        except (OSError, ValueError, MailError) as e:
            write_failed_round(self.s, n, e, self.last_touched or self.base)
            raise
        finally:
            self.base, self.notes, self.head = {}, {}, None
            self._save()
        return out


def patch_ref(office: Office, mbox_file: Path) -> Dict[str, Any]:
    """The refs entry that points at a round's .mbox inside the office, with its checksum."""
    if is_link_or_reparse_point(mbox_file):
        raise MailError(errors.ERROR_MESSAGES['mail.round_patch_path_is_unsafe'])
    data = read_bytes(mbox_file, MAIL_BLOB_MAX_BYTES)
    record = read_record(mbox_file.with_suffix(".yaml"))
    return {"patch": str(mbox_file.relative_to(office.root)).replace(os.sep, "/"), "sha256": checksum(data),
            "size": len(data), "round": record.get("round"),
            "touches": [str(t) for t in (record.get("touches") or [])][:MAX_RECORDED_TOUCHES]}
