"""
MCP server: Google Calendar (read + create only).

Exposes list_calendar_events / get_calendar_event / create_calendar_event.
Deliberately does NOT expose an update or delete tool -- the calendar.events
OAuth scope technically permits modifying/deleting events, but the actual
safety boundary for an autonomous agent is which tools are DEFINED here;
there is no update_calendar_event/delete_calendar_event tool, so the agent
cannot reach those Calendar API calls no matter what it asks for.

Auth: one-time interactive consent via google_workspace_auth.py (run it
directly once: `python3 /Users/albertogallini/jarvis/google_workspace_auth.py`).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path.home() / "jarvis"))

from mcp.server.fastmcp import FastMCP
from googleapiclient.discovery import build

import google_workspace_auth as auth

mcp = FastMCP("Google-Calendar")

MAX_RESULTS = 20
_service = None


def _calendar():
    global _service
    if _service is None:
        creds = auth.get_or_authenticate()
        _service = build("calendar", "v3", credentials=creds)
    return _service


def _fmt_event(ev: dict) -> str:
    start = ev.get("start", {}).get("dateTime") or ev.get("start", {}).get("date", "?")
    end = ev.get("end", {}).get("dateTime") or ev.get("end", {}).get("date", "?")
    attendees = ", ".join(a.get("email", "") for a in ev.get("attendees", []))
    return (
        f"id={ev.get('id')}\n"
        f"   Summary: {ev.get('summary', '(no title)')}\n"
        f"   Start: {start}\n"
        f"   End: {end}\n"
        f"   Location: {ev.get('location', '')}\n"
        + (f"   Attendees: {attendees}\n" if attendees else "")
    )


@mcp.tool()
def list_calendar_events(time_min: str = "", time_max: str = "", max_results: int = 10,
                          calendar_id: str = "primary") -> str:
    """
    List upcoming (or time-windowed) events. Read-only.

    :param time_min: RFC3339 timestamp, e.g. "2026-12-17T00:00:00Z". Empty = now.
    :param time_max: RFC3339 timestamp. Empty = no upper bound.
    :param max_results: How many events to return (default 10, max 20).
    :param calendar_id: Which calendar to read (default "primary").
    """
    max_results = max(1, min(int(max_results or 10), MAX_RESULTS))
    try:
        svc = _calendar()
        kwargs = {
            "calendarId": calendar_id, "maxResults": max_results,
            "singleEvents": True, "orderBy": "startTime",
        }
        if time_min:
            kwargs["timeMin"] = time_min
        else:
            import datetime
            kwargs["timeMin"] = datetime.datetime.utcnow().isoformat() + "Z"
        if time_max:
            kwargs["timeMax"] = time_max
        resp = svc.events().list(**kwargs).execute()
        items = resp.get("items", [])
        if not items:
            return "No events found in that window."
        lines = [f"Calendar events ({len(items)}):\n"]
        for i, ev in enumerate(items, 1):
            lines.append(f"{i}. {_fmt_event(ev)}")
        return "\n".join(lines)
    except Exception as e:
        sys.stderr.write(f"[MCP ERROR] list_calendar_events: {e}\n")
        return f"[Calendar list error: {e}]"


@mcp.tool()
def get_calendar_event(event_id: str, calendar_id: str = "primary") -> str:
    """
    Fetch full details of one event by id (from list_calendar_events' output).

    :param event_id: The event id.
    :param calendar_id: Which calendar it belongs to (default "primary").
    """
    try:
        svc = _calendar()
        ev = svc.events().get(calendarId=calendar_id, eventId=event_id).execute()
        return _fmt_event(ev) + f"\n   Description: {ev.get('description', '')}"
    except Exception as e:
        sys.stderr.write(f"[MCP ERROR] get_calendar_event: {e}\n")
        return f"[Calendar fetch error: {e}]"


@mcp.tool()
def create_calendar_event(summary: str, start: str, end: str, description: str = "",
                           location: str = "", attendees: str = "",
                           calendar_id: str = "primary") -> str:
    """
    Create a new calendar event.

    :param summary: Event title.
    :param start: RFC3339 start datetime, e.g. "2026-12-20T15:00:00-05:00".
    :param end: RFC3339 end datetime.
    :param description: Optional event description/notes.
    :param location: Optional location string.
    :param attendees: Optional comma-separated email addresses to invite.
    :param calendar_id: Which calendar to create it on (default "primary").
    """
    try:
        svc = _calendar()
        body = {
            "summary": summary,
            "description": description,
            "location": location,
            "start": {"dateTime": start},
            "end": {"dateTime": end},
        }
        if attendees:
            body["attendees"] = [{"email": a.strip()} for a in attendees.split(",") if a.strip()]
        created = svc.events().insert(calendarId=calendar_id, body=body).execute()
        return f"Event created (id={created.get('id')}): {created.get('htmlLink', '')}"
    except Exception as e:
        sys.stderr.write(f"[MCP ERROR] create_calendar_event: {e}\n")
        return f"[Calendar create error: {e}]"


if __name__ == "__main__":
    mcp.run(transport="stdio")
