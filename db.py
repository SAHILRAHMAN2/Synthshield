"""SQLite storage for SynthShield detection history."""
import csv
import io
import json
import os
import sqlite3
import tempfile
import threading
from datetime import datetime, timezone

BASE = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.environ.get("SYNTHSHIELD_DB_PATH", os.path.join(BASE, "synthshield.db"))
DB_ERROR = None
_LOCK = threading.Lock()


def _candidate_paths(path=None):
    if path:
        return [path]
    if os.environ.get("SYNTHSHIELD_DB_PATH"):
        return [os.environ["SYNTHSHIELD_DB_PATH"]]
    local_app = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
    return [
        os.path.join(BASE, "synthshield.db"),
        os.path.join(local_app, "SynthShield", "synthshield.db"),
        os.path.join(tempfile.gettempdir(), "synthshield.db"),
    ]


def _connect(path=None):
    target = path or DB_PATH
    parent = os.path.dirname(os.path.abspath(target))
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(target, timeout=10.0)
    conn.row_factory = sqlite3.Row
    return conn


def _ensure_schema(conn):
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS detections (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT UNIQUE NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            media_type TEXT NOT NULL,
            file_name TEXT NOT NULL,
            verdict TEXT NOT NULL,
            overall_score REAL,
            face_score REAL,
            video_score REAL,
            audio_score REAL,
            bio_score REAL,
            seam_score REAL,
            fft_index REAL,
            duration_s REAL,
            flags_count INTEGER NOT NULL DEFAULT 0,
            details_json TEXT
        )
        """
    )
    conn.execute("CREATE INDEX IF NOT EXISTS idx_detections_updated ON detections(updated_at DESC)")
    conn.commit()


def init_db(path=None):
    global DB_PATH, DB_ERROR
    last_err = None
    for candidate in _candidate_paths(path):
        try:
            with _LOCK, _connect(candidate) as conn:
                _ensure_schema(conn)
            if path is None:
                DB_PATH = candidate
            DB_ERROR = None
            return DB_PATH
        except Exception as e:
            last_err = e
    DB_ERROR = str(last_err)
    raise last_err


def verdict_for(score):
    if score is None:
        return "INCONCLUSIVE"
    return "DEEPFAKE" if float(score) >= 0.5 else "AUTHENTIC"


def _row_to_dict(row):
    d = dict(row)
    raw = d.pop("details_json", None)
    if raw:
        try:
            d["details"] = json.loads(raw)
        except Exception:
            d["details"] = None
    else:
        d["details"] = None
    return d


def upsert_detection(
    session_id,
    media_type="unknown",
    file_name="—",
    overall_score=None,
    face_score=None,
    video_score=None,
    audio_score=None,
    bio_score=None,
    seam_score=None,
    fft_index=None,
    duration_s=None,
    flags_count=0,
    details=None,
    path=None,
):
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    sid = (session_id or "anon")[:64]
    mtype = (media_type or "unknown")[:32]
    fname = (file_name or "—")[:260]
    details_str = json.dumps(details) if details is not None else None

    with _LOCK, _connect(path) as conn:
        existing = conn.execute("SELECT * FROM detections WHERE session_id = ?", (sid,)).fetchone()
        if existing is not None:
            ex = dict(existing)
            if mtype == "unknown" and ex.get("media_type"):
                mtype = ex["media_type"]
            if fname == "—" and ex.get("file_name"):
                fname = ex["file_name"]
            face_score = face_score if face_score is not None else ex.get("face_score")
            video_score = video_score if video_score is not None else ex.get("video_score")
            audio_score = audio_score if audio_score is not None else ex.get("audio_score")
            bio_score = bio_score if bio_score is not None else ex.get("bio_score")
            seam_score = seam_score if seam_score is not None else ex.get("seam_score")
            fft_index = fft_index if fft_index is not None else ex.get("fft_index")
            duration_s = duration_s if duration_s is not None else ex.get("duration_s")
            flags_count = max(int(flags_count or 0), int(ex.get("flags_count") or 0))
            if details_str is None:
                details_str = ex.get("details_json")

        if overall_score is None:
            parts = [v for v in (face_score, video_score, audio_score) if v is not None]
            overall_score = (sum(parts) / len(parts)) if parts else None

        verdict = verdict_for(overall_score)
        if existing is None:
            conn.execute(
                """
                INSERT INTO detections (
                    session_id, created_at, updated_at, media_type, file_name, verdict,
                    overall_score, face_score, video_score, audio_score,
                    bio_score, seam_score, fft_index, duration_s, flags_count, details_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid, now, now, mtype, fname, verdict,
                    overall_score, face_score, video_score, audio_score,
                    bio_score, seam_score, fft_index, duration_s, int(flags_count or 0), details_str,
                ),
            )
        else:
            conn.execute(
                """
                UPDATE detections SET
                    updated_at = ?, media_type = ?, file_name = ?, verdict = ?,
                    overall_score = ?, face_score = ?, video_score = ?, audio_score = ?,
                    bio_score = ?, seam_score = ?, fft_index = ?, duration_s = ?,
                    flags_count = ?, details_json = ?
                WHERE session_id = ?
                """,
                (
                    now, mtype, fname, verdict,
                    overall_score, face_score, video_score, audio_score,
                    bio_score, seam_score, fft_index, duration_s,
                    int(flags_count or 0), details_str, sid,
                ),
            )
        conn.commit()
        row = conn.execute("SELECT * FROM detections WHERE session_id = ?", (sid,)).fetchone()
        return _row_to_dict(row)


def list_detections(limit=100, offset=0, media_type=None, verdict=None, path=None):
    where = []
    params = []
    if media_type:
        where.append("media_type = ?")
        params.append(media_type)
    if verdict:
        where.append("verdict = ?")
        params.append(verdict)
    clause = ("WHERE " + " AND ".join(where)) if where else ""
    with _LOCK, _connect(path) as conn:
        total = conn.execute(f"SELECT COUNT(*) FROM detections {clause}", params).fetchone()[0]
        rows = conn.execute(
            f"SELECT * FROM detections {clause} ORDER BY updated_at DESC, id DESC LIMIT ? OFFSET ?",
            [*params, int(limit), int(offset)],
        ).fetchall()
        return [_row_to_dict(r) for r in rows], total


def delete_detection(det_id, path=None):
    with _LOCK, _connect(path) as conn:
        cur = conn.execute("DELETE FROM detections WHERE id = ?", (int(det_id),))
        conn.commit()
        return cur.rowcount > 0


def clear_detections(path=None):
    with _LOCK, _connect(path) as conn:
        cur = conn.execute("DELETE FROM detections")
        conn.commit()
        return cur.rowcount


def export_csv(path=None):
    rows, _ = list_detections(limit=10000, offset=0, path=path)
    out = io.StringIO()
    cols = [
        "id", "session_id", "created_at", "updated_at", "media_type", "file_name",
        "verdict", "overall_score", "face_score", "video_score", "audio_score",
        "bio_score", "seam_score", "fft_index", "duration_s", "flags_count",
    ]
    w = csv.DictWriter(out, fieldnames=cols)
    w.writeheader()
    for r in rows:
        w.writerow({k: r.get(k) for k in cols})
    return out.getvalue()
