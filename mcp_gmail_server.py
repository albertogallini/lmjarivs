"""
MCP server: Gmail (read + create-draft only).

Exposes search_emails / get_email / create_email_draft. Deliberately does
NOT expose anything that sends, deletes, or modifies existing mail -- the
OAuth scopes themselves (gmail.readonly + gmail.compose) are reused from
google_workspace_auth.py, but the actual safety boundary for an autonomous
agent is which tools are DEFINED here: there is no send_email, no
delete_email, no modify_labels tool, so the agent cannot reach those
Gmail API calls no matter what it asks for.

Auth: one-time interactive consent via google_workspace_auth.py (run it
directly once: `python3 /Users/albertogallini/jarvis/google_workspace_auth.py`).
"""
import base64
import sys
from email.mime.text import MIMEText
from pathlib import Path

sys.path.insert(0, str(Path.home() / "jarvis"))

from mcp.server.fastmcp import FastMCP
from googleapiclient.discovery import build

import google_workspace_auth as auth

mcp = FastMCP("Gmail")

MAX_RESULTS = 10
_service = None


def _gmail():
    global _service
    if _service is None:
        creds = auth.get_or_authenticate()
        _service = build("gmail", "v1", credentials=creds)
    return _service


def _header(headers: list[dict], name: str) -> str:
    for h in headers:
        if h.get("name", "").lower() == name.lower():
            return h.get("value", "")
    return ""


@mcp.tool()
def search_emails(query: str = "", max_results: int = 10) -> str:
    """
    Search Gmail messages. Read-only.

    :param query: Gmail search syntax (e.g. "from:alice subject:invoice
                  is:unread newer_than:7d"). Empty string lists the most
                  recent messages instead.
    :param max_results: How many messages to return (default 10, max 10).
    """
    max_results = max(1, min(int(max_results or 10), MAX_RESULTS))
    try:
        svc = _gmail()
        resp = svc.users().messages().list(
            userId="me", q=query or None, maxResults=max_results
        ).execute()
        msgs = resp.get("messages", [])
        if not msgs:
            return f"No messages found for query: {query!r}."
        lines = [f"Gmail results for {query!r}:\n"]
        for i, m in enumerate(msgs, 1):
            full = svc.users().messages().get(
                userId="me", id=m["id"], format="metadata",
                metadataHeaders=["From", "Subject", "Date"],
            ).execute()
            headers = full.get("payload", {}).get("headers", [])
            lines.append(
                f"{i}. id={m['id']}\n"
                f"   From: {_header(headers, 'From')}\n"
                f"   Subject: {_header(headers, 'Subject')}\n"
                f"   Date: {_header(headers, 'Date')}\n"
                f"   Snippet: {full.get('snippet', '')}\n"
            )
        return "\n".join(lines)
    except Exception as e:
        sys.stderr.write(f"[MCP ERROR] search_emails: {e}\n")
        return f"[Gmail search error: {e}]"


@mcp.tool()
def get_email(message_id: str) -> str:
    """
    Fetch the full plain-text body of one Gmail message by id (from
    search_emails' output).

    :param message_id: The Gmail message id.
    """
    try:
        svc = _gmail()
        full = svc.users().messages().get(userId="me", id=message_id, format="full").execute()
        headers = full.get("payload", {}).get("headers", [])

        def _walk(part) -> str:
            if part.get("mimeType") == "text/plain" and part.get("body", {}).get("data"):
                return base64.urlsafe_b64decode(part["body"]["data"]).decode("utf-8", "replace")
            for sub in part.get("parts", []) or []:
                text = _walk(sub)
                if text:
                    return text
            return ""

        body = _walk(full.get("payload", {})) or "[no plain-text body found]"
        return (
            f"From: {_header(headers, 'From')}\n"
            f"Subject: {_header(headers, 'Subject')}\n"
            f"Date: {_header(headers, 'Date')}\n\n"
            f"{body}"
        )
    except Exception as e:
        sys.stderr.write(f"[MCP ERROR] get_email: {e}\n")
        return f"[Gmail fetch error: {e}]"


@mcp.tool()
def create_email_draft(to: str, subject: str, body: str) -> str:
    """
    Create a Gmail DRAFT (saved in Drafts, never sent automatically).

    :param to: Recipient email address.
    :param subject: Subject line.
    :param body: Plain-text body.
    """
    try:
        svc = _gmail()
        message = MIMEText(body)
        message["to"] = to
        message["subject"] = subject
        raw = base64.urlsafe_b64encode(message.as_bytes()).decode()
        draft = svc.users().drafts().create(
            userId="me", body={"message": {"raw": raw}}
        ).execute()
        return f"Draft created (id={draft.get('id')}) -- saved to Drafts, NOT sent."
    except Exception as e:
        sys.stderr.write(f"[MCP ERROR] create_email_draft: {e}\n")
        return f"[Gmail draft error: {e}]"


if __name__ == "__main__":
    mcp.run(transport="stdio")
