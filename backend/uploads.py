"""Shared upload-persist pipeline: decode a user-uploaded file and store it as a Document.

Both upload surfaces run the same decode → embed → persist steps and used to hand-implement
them: ``main.stream_run`` (chat attachments, anchored to the conversation) and
``api.upload_project_document`` (project reference docs, anchored to the project as a
``KbSource``). :func:`persist_upload` is that pipeline once; the per-site differences
(anchoring, vertex type, tolerance, size validation) stay with the callers.
"""

from __future__ import annotations

import base64
import binascii
import logging
from typing import TYPE_CHECKING, Any

from backend.db import repository as repo

if TYPE_CHECKING:
    from backend.db.arcade_db import ArcadeClient
    from backend.embeddings import Embedder

logger = logging.getLogger("agent_graph.uploads")

# Mime types stored (and handed to the model) as base64 BinaryContent — images and PDFs. Every
# other type is decoded to text. Shared by main.build_user_content, the chat-upload persist, and
# the project-upload endpoint so all three classify a file the same way.
_BINARY_PREFIXES = ("image/",)
_BINARY_EXACT = frozenset({"application/pdf"})


def is_binary_attachment(mime: str) -> bool:
    """True for mime types kept as base64 binaries (images + PDF), else decoded as text."""
    mime = (mime or "").lower()
    return mime in _BINARY_EXACT or any(mime.startswith(p) for p in _BINARY_PREFIXES)


def decoded_size(data: str) -> int | None:
    """Decoded byte size of a base64 payload, or ``None`` when it isn't valid base64.

    Backs the API layer's upload validation so chat attachments and project uploads enforce the
    same size cap the same way.
    """
    try:
        return len(base64.b64decode(data, validate=True))
    except (binascii.Error, ValueError):
        return None


async def persist_upload(
    db: "ArcadeClient",
    user_id: str,
    *,
    filename: Any,
    mime_type: Any,
    data: str,
    conversation_id: str | None = None,
    project_id: str | None = None,
    vertex_type: str = "Document",
    embedder: "Embedder | None" = None,
) -> dict[str, Any]:
    """Decode one uploaded file and persist it as a Document vertex; returns its metadata.

    Binary mimes (images/PDF) stay base64; everything else is decoded to text and — when an
    ``embedder`` is supplied — embedded so semantic document search can rank it (embedding is
    best-effort: a failure degrades to the LIKE fallback, never raises). Anchor the document to
    a conversation (chat uploads) or a project (reference docs) via the matching id; a ``Kb*``
    ``vertex_type`` selects a knowledge-base subtype. Decode/persist errors propagate — callers
    own their tolerance (stream_run logs per file; the API validates up front).

    Returns ``{"document_id", "filename", "mime_type", "encoding"}`` (name/mime defaulted).
    """
    mime = str(mime_type or "application/octet-stream")
    name = str(filename or "upload")
    if is_binary_attachment(mime):
        body, encoding = data, "base64"
    else:
        body, encoding = base64.b64decode(data).decode("utf-8", errors="replace"), "text"
    embedding = None
    if encoding == "text" and embedder is not None:
        try:
            embedding = await embedder.embed(body)
        except Exception:  # noqa: BLE001 — embedding is best-effort.
            logger.warning("embedding uploaded file %r failed", name, exc_info=True)
    document_id = await repo.create_document(
        db,
        user_id,
        conversation_id,
        title=name,
        content=body,
        mime_type=mime,
        encoding=encoding,
        project_id=project_id,
        embedding=embedding,
        vertex_type=vertex_type,
    )
    return {
        "document_id": document_id,
        "filename": name,
        "mime_type": mime,
        "encoding": encoding,
    }
