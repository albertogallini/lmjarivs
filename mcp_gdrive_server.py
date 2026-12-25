"""
MCP server: Google Drive (read-only).

Exposes search_drive_files / get_drive_file. No create/update/delete tool
exists -- diagnosed live: requesting the drive.file scope (to also allow
creating new files) broke files.list() silently, returning zero results
even for an account with real Drive content (confirmed by testing
drive.readonly alone against the same account, which listed files
correctly) -- see google_workspace_auth.py's own docstring. Read-only
access that actually works was chosen over a creation feature that
silently breaks search.

Auth: one-time interactive consent via google_workspace_auth.py (run it
directly once: `python3 /Users/albertogallini/jarvis/google_workspace_auth.py`).
"""
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "jarvis"))

from mcp.server.fastmcp import FastMCP
from googleapiclient.discovery import build
from googleapiclient.http import MediaIoBaseDownload

import google_workspace_auth as auth

mcp = FastMCP("Google-Drive")

MAX_RESULTS = 15
FOLDER_MIME = "application/vnd.google-apps.folder"
DOC_MIME = "application/vnd.google-apps.document"
PDF_MIME = "application/pdf"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"

_service = None


def _drive():
    global _service
    if _service is None:
        creds = auth.get_or_authenticate()
        _service = build("drive", "v3", credentials=creds, cache_discovery=False)
    return _service


@mcp.tool()
def search_drive_files(query: str = "", max_results: int = 15) -> str:
    """
    Search Google Drive by filename (read-only). Use Drive's query syntax,
    e.g. "name contains 'budget'" -- plain text is also accepted and
    treated as a name-contains search.

    :param query: Drive search query, or plain text to search filenames.
                  Empty string lists the most recently modified files.
    :param max_results: How many files to return (default 15, max 15).
    """
    max_results = max(1, min(int(max_results or 15), MAX_RESULTS))
    try:
        svc = _drive()
        q = "trashed = false"
        if query:
            if " contains " in query or " = " in query or "'" in query:
                q += f" and ({query})"
            else:
                safe = query.replace("'", "\\'")
                q += f" and name contains '{safe}'"
        resp = svc.files().list(
            q=q, pageSize=max_results,
            fields="files(id, name, mimeType, modifiedTime, size)",
            orderBy="modifiedTime desc",
        ).execute()
        files = resp.get("files", [])
        if not files:
            return f"No Drive files found for: {query!r}."
        lines = [f"Drive results for {query!r}:\n"]
        for i, f in enumerate(files, 1):
            kind = "folder" if f.get("mimeType") == FOLDER_MIME else f.get("mimeType", "")
            lines.append(
                f"{i}. {f['name']}  (id={f['id']})\n"
                f"   type: {kind}, modified: {f.get('modifiedTime', '?')}\n"
            )
        return "\n".join(lines)
    except Exception as e:
        sys.stderr.write(f"[MCP ERROR] search_drive_files: {e}\n")
        return f"[Drive search error: {e}]"


def _download_bytes(svc, file_id: str) -> bytes:
    request = svc.files().get_media(fileId=file_id)
    buffer = io.BytesIO()
    downloader = MediaIoBaseDownload(buffer, request)
    done = False
    while not done:
        _, done = downloader.next_chunk()
    return buffer.getvalue()


def _export_bytes(svc, file_id: str, mime_type: str) -> bytes:
    request = svc.files().export_media(fileId=file_id, mimeType=mime_type)
    buffer = io.BytesIO()
    downloader = MediaIoBaseDownload(buffer, request)
    done = False
    while not done:
        _, done = downloader.next_chunk()
    return buffer.getvalue()


@mcp.tool()
def get_drive_file(file_id: str) -> str:
    """
    Read a file's text content by id (from search_drive_files' output).
    Handles native Google Docs, PDFs, and Word (.docx) files; other types
    report their name/mime type only (binary content isn't returned here).

    :param file_id: The Drive file id.
    """
    try:
        svc = _drive()
        meta = svc.files().get(fileId=file_id, fields="name, mimeType").execute()
        name, mime_type = meta.get("name", "Untitled"), meta.get("mimeType")

        if mime_type == DOC_MIME:
            text = _export_bytes(svc, file_id, "text/plain").decode("utf-8", "replace")
        elif mime_type == PDF_MIME:
            from pypdf import PdfReader
            reader = PdfReader(io.BytesIO(_download_bytes(svc, file_id)))
            text = "\n\n".join(page.extract_text() or "" for page in reader.pages).strip()
        elif mime_type == DOCX_MIME:
            from docx import Document
            doc = Document(io.BytesIO(_download_bytes(svc, file_id)))
            text = "\n".join(p.text for p in doc.paragraphs).strip()
        else:
            return f"'{name}' is a {mime_type} file -- content extraction isn't supported for this type."

        return f"'{name}' ({mime_type}):\n\n{text[:8000]}"
    except Exception as e:
        sys.stderr.write(f"[MCP ERROR] get_drive_file: {e}\n")
        return f"[Drive fetch error: {e}]"


if __name__ == "__main__":
    mcp.run(transport="stdio")
