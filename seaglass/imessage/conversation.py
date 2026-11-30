from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Sequence

from seaglass.imessage.attributedbody import decode_attributed_body
from seaglass.imessage.source import apple_timestamp_sql, apple_to_unix

if TYPE_CHECKING:
    from seaglass.imessage.contacts import ContactIndex

# Stay well under SQLite's default 999-variable limit for `IN (...)`.
_SQLITE_VARIABLE_BATCH = 800


def resolve_sender(is_from_me: int, handle: Optional[str], contact_index: Optional[ContactIndex]) -> Optional[str]:
    if is_from_me or handle is None:
        return None
    if contact_index is not None:
        name = contact_index.resolve_handle(handle)
        if name is not None:
            return name
    return handle


def _attachment_label(mime_type: Optional[str], uti: Optional[str], is_sticker: int) -> str:
    """Best-effort label when chat.db has only a MIME type or UTI."""
    if is_sticker:
        return 'Sticker'
    mime = (mime_type or '').lower()
    uti_value = (uti or '').lower()
    if mime == 'image/gif' or 'gif' in uti_value:
        return 'GIF'
    if mime.startswith('image/') or uti_value.startswith('public.hei') or uti_value in {'public.jpeg', 'public.png'}:
        return 'Photo'
    if mime.startswith('video/') or 'movie' in uti_value or 'mpeg-4' in uti_value:
        return 'Video'
    if mime.startswith('audio/') or 'audio' in uti_value:
        return 'Audio message'
    if mime == 'application/pdf' or uti_value == 'com.adobe.pdf':
        return 'PDF'
    if mime == 'text/vcard' or 'vcard' in uti_value:
        return 'Contact card'
    return 'Attachment'


def fetch_attachment_kinds(chat_con, msg_ids: Sequence[int]) -> dict[int, str]:
    """Map message IDs to attachment labels without opening attachment files.

    The `attachment` table's columns vary between macOS releases. Use
    literals for missing columns rather than failing the whole read.
    """
    if not msg_ids:
        return {}
    available = {row[1] for row in chat_con.execute("PRAGMA im.table_info(attachment)")}
    if not available:
        return {}
    mime_expr = "a.mime_type" if "mime_type" in available else "NULL"
    uti_expr = "a.uti" if "uti" in available else "NULL"
    sticker_expr = "COALESCE(a.is_sticker, 0)" if "is_sticker" in available else "0"

    kinds: dict[int, str] = {}
    for start in range(0, len(msg_ids), _SQLITE_VARIABLE_BATCH):
        batch = msg_ids[start:start + _SQLITE_VARIABLE_BATCH]
        placeholders = ",".join("?" for _ in batch)
        by_message: dict[int, list[str]] = {}
        for message_id, mime_type, uti, is_sticker in chat_con.execute(
            f"""
            SELECT maj.message_id, {mime_expr}, {uti_expr}, {sticker_expr}
            FROM im.message_attachment_join maj
            JOIN im.attachment a ON a.ROWID = maj.attachment_id
            WHERE maj.message_id IN ({placeholders})
            """,
            list(batch),
        ):
            by_message.setdefault(message_id, []).append(
                _attachment_label(mime_type, uti, is_sticker)
            )
        for message_id, labels in by_message.items():
            if len(labels) == 1:
                kinds[message_id] = labels[0]
            elif len(set(labels)) == 1:
                kinds[message_id] = f'{len(labels)} {labels[0].lower()}s'
            else:
                kinds[message_id] = f'{len(labels)} attachments'
    return kinds


def fetch_conversation(
    chat_con,
    chat_id: int,
    around_ts: Optional[float] = None,
    limit: int = 50,
    contact_index: Optional[ContactIndex] = None,
) -> dict:
    if around_ts is not None:
        id_date_rows = chat_con.execute(
            f"""
            SELECT m.ROWID, m.date
            FROM im.message m
            JOIN im.chat_message_join cmj ON cmj.message_id = m.ROWID
            WHERE cmj.chat_id = ? AND m.associated_message_type = 0
            ORDER BY {apple_timestamp_sql()} ASC, m.ROWID ASC
            """,
            (chat_id,),
        ).fetchall()
        if not id_date_rows:
            target_ids = []
        else:
            converted = [(rowid, apple_to_unix(date)) for rowid, date in id_date_rows]
            closest_idx = min(range(len(converted)), key=lambda i: abs(converted[i][1] - around_ts))
            half = limit // 2
            lo = max(0, closest_idx - half)
            hi = min(len(converted), lo + limit)
            lo = max(0, hi - limit)
            target_ids = [rowid for rowid, _ in converted[lo:hi]]
        if not target_ids:
            return {"chat_id": chat_id, "n_messages": 0, "messages": []}
        placeholders = ",".join("?" for _ in target_ids)
        query = f"""
            SELECT m.ROWID, m.text, m.attributedBody, m.date, m.is_from_me, h.id
            FROM im.message m
            LEFT JOIN im.handle h ON h.ROWID = m.handle_id
            WHERE m.ROWID IN ({placeholders})
        """
        rows = chat_con.execute(query, target_ids).fetchall()
    else:
        rows = chat_con.execute(
            f"""
            SELECT m.ROWID, m.text, m.attributedBody, m.date, m.is_from_me, h.id
            FROM im.message m
            JOIN im.chat_message_join cmj ON cmj.message_id = m.ROWID
            LEFT JOIN im.handle h ON h.ROWID = m.handle_id
            WHERE cmj.chat_id = ? AND m.associated_message_type = 0
            ORDER BY {apple_timestamp_sql()} DESC, m.ROWID DESC
            LIMIT ?
            """,
            (chat_id, limit),
        ).fetchall()

    messages = []
    attachment_kinds = fetch_attachment_kinds(chat_con, [row[0] for row in rows])
    for rowid, text, attributed_body, date, is_from_me, handle in rows:
        if not text and attributed_body:
            text = decode_attributed_body(attributed_body)
        kind = attachment_kinds.get(rowid)
        if not (text or "").strip() and not kind:
            continue  # system row with no content
        messages.append({
            "message_id": rowid,
            "ts": apple_to_unix(date),
            "is_from_me": bool(is_from_me),
            "sender": resolve_sender(is_from_me, handle, contact_index),
            "text": text,
            "has_attachment": kind is not None,
            "attachment_kind": kind,
        })

    messages.sort(key=lambda m: m["ts"])
    return {
        "chat_id": chat_id,
        "n_messages": len(messages),
        "messages": messages,
    }
