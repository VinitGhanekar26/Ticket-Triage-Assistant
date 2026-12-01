"""Systematic Streamlit UI for Ticket Triage Assistant with live reply updates."""

from __future__ import annotations

import html
import logging
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import streamlit as st
from dotenv import load_dotenv

import db
import seed_data
import services
import validators

load_dotenv(dotenv_path=Path(__file__).resolve().parent / ".env", override=False)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)

LIVE_POLL_SECONDS = 3
IST = timezone(timedelta(hours=5, minutes=30), name="IST")

PAGE_NAMES: tuple[str, ...] = (
    "Tickets",
    "Ticket Detail",
    "Live Replies",
    "Create Ticket",
    "Notifications",
    "Metrics",
)

PRIORITY_RANK: dict[str, int] = {
    "Urgent": 4,
    "High": 3,
    "Medium": 2,
    "Low": 1,
}

PRIORITY_STYLE: dict[str, tuple[str, str, str]] = {
    "Urgent": ("rgba(239, 68, 68, 0.18)", "#ef4444", "rgba(239, 68, 68, 0.45)"),
    "High": ("rgba(249, 115, 22, 0.18)", "#f97316", "rgba(249, 115, 22, 0.45)"),
    "Medium": ("rgba(59, 130, 246, 0.18)", "#3b82f6", "rgba(59, 130, 246, 0.45)"),
    "Low": ("rgba(34, 197, 94, 0.18)", "#22c55e", "rgba(34, 197, 94, 0.45)"),
}

STATUS_STYLE: dict[str, tuple[str, str, str]] = {
    "Open": ("rgba(14, 165, 233, 0.16)", "#0ea5e9", "rgba(14, 165, 233, 0.4)"),
    "Closed": ("rgba(148, 163, 184, 0.18)", "#94a3b8", "rgba(148, 163, 184, 0.4)"),
}

DOMAIN_STYLE: dict[str, tuple[str, str, str]] = {
    "ok": ("rgba(34, 197, 94, 0.15)", "#22c55e", "rgba(34, 197, 94, 0.35)"),
    "disposable": ("rgba(239, 68, 68, 0.18)", "#ef4444", "rgba(239, 68, 68, 0.4)"),
    "unknown": ("rgba(148, 163, 184, 0.16)", "#94a3b8", "rgba(148, 163, 184, 0.35)"),
}

SENDER_STYLE: dict[str, tuple[str, str, str]] = {
    "Customer": ("rgba(59, 130, 246, 0.16)", "#3b82f6", "rgba(59, 130, 246, 0.38)"),
    "Agent": ("rgba(16, 185, 129, 0.16)", "#10b981", "rgba(16, 185, 129, 0.38)"),
}


def _inject_styles() -> None:
    """Apply clean, theme-neutral CSS for badges, reply blocks, and summary panels."""
    st.markdown(
        """
        <style>
        .tta-badge {
            display: inline-block;
            padding: 0.14rem 0.52rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            line-height: 1.35;
            margin-right: 0.32rem;
            vertical-align: middle;
        }
        .tta-summary-box {
            border-left: 3px solid #3b82f6;
            background: rgba(59, 130, 246, 0.08);
            padding: 0.65rem 0.9rem;
            border-radius: 0.4rem;
            margin: 0.4rem 0 0.6rem 0;
        }
        .tta-reply-preview {
            border-left: 3px solid rgba(148, 163, 184, 0.65);
            background: rgba(148, 163, 184, 0.08);
            padding: 0.5rem 0.8rem;
            border-radius: 0.35rem;
            margin-top: 0.45rem;
            font-size: 0.9rem;
        }
        .tta-msg-body {
            white-space: pre-wrap;
            word-break: break-word;
            line-height: 1.5;
            margin-top: 0.25rem;
        }
        .tta-subtle {
            font-size: 0.82rem;
            opacity: 0.78;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _badge_html(label: str, style: tuple[str, str, str]) -> str:
    """Build an HTML badge pill with translucent theme-safe colors."""
    bg, fg, border = style
    safe_label = html.escape(label)
    return (
        f'<span class="tta-badge" style="background:{bg}; color:{fg}; '
        f'border:1px solid {border};">{safe_label}</span>'
    )


def _priority_badges_html(priority: str, overridden: bool | int = False) -> str:
    """Render priority badge plus optional rule-override indicator."""
    style = PRIORITY_STYLE.get(priority, ("rgba(148,163,184,0.16)", "#94a3b8", "rgba(148,163,184,0.35)"))
    badges = _badge_html(priority, style)
    if overridden:
        badges += _badge_html(
            "overridden by rule",
            ("rgba(168, 85, 247, 0.18)", "#a855f7", "rgba(168, 85, 247, 0.45)"),
        )
    return badges


def _status_badge_html(status: str) -> str:
    """Render Open/Closed status badge."""
    style = STATUS_STYLE.get(status, ("rgba(148,163,184,0.16)", "#94a3b8", "rgba(148,163,184,0.35)"))
    return _badge_html(status, style)


def _domain_badge_html(domain_flag: str) -> str:
    """Render Disify domain_flag badge."""
    style = DOMAIN_STYLE.get(domain_flag, DOMAIN_STYLE["unknown"])
    return _badge_html(f"domain: {domain_flag}", style)


def _sender_badge_html(sender_type: str) -> str:
    """Render Customer/Agent sender badge."""
    style = SENDER_STYLE.get(sender_type, ("rgba(148,163,184,0.16)", "#94a3b8", "rgba(148,163,184,0.35)"))
    return _badge_html(sender_type, style)


def _render_message_text(text: str) -> None:
    """Render message text safely with preserved newlines and no accidental LaTeX math."""
    safe = html.escape(text or "")
    st.markdown(f'<div class="tta-msg-body">{safe}</div>', unsafe_allow_html=True)


def _format_ist_now() -> str:
    """Return the current date and time formatted in Indian Standard Time (IST)."""
    return datetime.now(IST).strftime("%d %b %Y, %I:%M:%S %p IST")


def _format_timestamp(iso_ts: str) -> str:
    """Convert an ISO-8601 UTC timestamp to IST date/time with relative age."""
    if not iso_ts:
        return "—"
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        dt_utc = dt.astimezone(timezone.utc)
        dt_ist = dt.astimezone(IST)
        delta_sec = max(0, int((datetime.now(timezone.utc) - dt_utc).total_seconds()))
        if delta_sec < 60:
            rel = "just now"
        elif delta_sec < 3600:
            rel = f"{delta_sec // 60}m ago"
        elif delta_sec < 86400:
            rel = f"{delta_sec // 3600}h ago"
        else:
            rel = f"{delta_sec // 86400}d ago"
        return f"{dt_ist.strftime('%d %b %Y, %I:%M:%S %p IST')} ({rel})"
    except ValueError:
        return iso_ts


def _navigate_to(page: str, ticket_id: int | None = None) -> None:
    """Queue a top-level page switch and trigger a full app rerun safely."""
    st.session_state["pending_page"] = page
    if ticket_id is not None:
        st.session_state["selected_ticket_id"] = ticket_id
    st.rerun(scope="app")


def _provider_status_summary() -> tuple[str, str, bool]:
    """Return (provider, model_name, is_configured) without exposing secrets."""
    provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower()
    if provider == "groq":
        key = os.getenv("GROQ_API_KEY", "").strip()
        model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant").strip() or "llama-3.1-8b-instant"
        configured = key not in ("", "your_groq_api_key_here", "your-groq-api-key-here")
    else:
        provider = "gemini"
        key = os.getenv("GEMINI_API_KEY", "").strip()
        model = os.getenv("GEMINI_MODEL", "gemini-3.1-flash-lite").strip() or "gemini-3.1-flash-lite"
        configured = key not in ("", "your_gemini_api_key_here", "your-gemini-api-key-here")
    return provider, model, configured


def _sync_caption(live_enabled: bool) -> str:
    """Return a concise live-sync status string with current IST date and time."""
    now_str = _format_ist_now()
    if live_enabled:
        return f"Live auto-refresh every {LIVE_POLL_SECONDS}s · Synced at {now_str}"
    return f"Auto-refresh paused · Snapshot from {now_str}"


# ---------------------------------------------------------------------------
# Live Overview KPI Strip
# ---------------------------------------------------------------------------

def _render_overview_strip_body() -> None:
    """Render live present IST clock and top-level queue/reply KPIs."""
    st.caption(f"🕒 **Present Time (IST):** `{_format_ist_now()}`")
    metrics = db.get_metrics()
    open_count = metrics["by_status"]["Open"]
    closed_count = metrics["by_status"]["Closed"]
    urgent_count = metrics["by_priority"]["Urgent"]
    high_count = metrics["by_priority"]["High"]
    customer_replies = metrics["replies_by_sender"]["Customer"]
    agent_replies = metrics["replies_by_sender"]["Agent"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Open Tickets", open_count, f"{closed_count} closed", delta_color="off")
    c2.metric("Urgent / High", urgent_count + high_count, f"{urgent_count} urgent · {high_count} high", delta_color="off")
    c3.metric("Total Replies", metrics["total_replies"], f"{customer_replies} customer · {agent_replies} agent", delta_color="off")
    c4.metric("Tokens Used", f"{metrics['total_tokens']:,}", f"avg {metrics['avg_tokens_per_ticket']:.0f} / ticket", delta_color="off")


@st.fragment(run_every=LIVE_POLL_SECONDS)
def _render_overview_strip_live() -> None:
    _render_overview_strip_body()


# ---------------------------------------------------------------------------
# Page 1: Tickets Queue
# ---------------------------------------------------------------------------

def _matches_ticket_filters(
    ticket: dict[str, Any],
    area_filter: str,
    search_query: str,
    preview: dict[str, Any] | None,
) -> bool:
    """Check area and text search filters against ticket and latest reply preview."""
    if area_filter != "All" and ticket["product_area"] != area_filter:
        return False
    if search_query.strip():
        needle = search_query.strip().lower()
        haystack = " ".join(
            [
                str(ticket.get("subject", "")),
                str(ticket.get("customer_email", "")),
                str(ticket.get("ai_summary", "")),
                str((preview or {}).get("message", "")),
            ]
        ).lower()
        return needle in haystack
    return True


def _render_tickets_feed_body() -> None:
    """Render filtered ticket queue cards with latest real-time reply previews."""
    status_filter = st.session_state.get("tickets_status_filter", "All")
    priority_filter = st.session_state.get("tickets_priority_filter", "All")
    area_filter = st.session_state.get("tickets_area_filter", "All")
    sort_mode = st.session_state.get("tickets_sort_mode", "Last Activity (Newest)")
    search_query = st.session_state.get("tickets_search_query", "")
    live_enabled = st.session_state.get("live_refresh", True)

    tickets = db.list_tickets(status=status_filter, priority=priority_filter)
    previews = db.get_ticket_reply_previews()
    filtered = [
        t
        for t in tickets
        if _matches_ticket_filters(t, area_filter, search_query, previews.get(t["id"]))
    ]

    if sort_mode == "Priority (Highest First)":
        filtered.sort(
            key=lambda t: (PRIORITY_RANK.get(t["priority"], 0), t["last_activity"], t["id"]),
            reverse=True,
        )
    elif sort_mode == "Ticket ID (Newest)":
        filtered.sort(key=lambda t: t["id"], reverse=True)

    st.caption(f"Showing **{len(filtered)}** ticket(s) · {_sync_caption(live_enabled)}")
    if not filtered:
        st.info("No tickets match the current filters.")
        return

    for ticket in filtered:
        tid = ticket["id"]
        preview = previews.get(tid)
        actual_replies = preview["actual_count"] if preview else ticket["reply_count"]

        with st.container(border=True):
            top_left, top_right = st.columns([4.5, 1.1])
            with top_left:
                badges_html = (
                    f"{_priority_badges_html(ticket['priority'], ticket['priority_overridden'])}"
                    f"{_status_badge_html(ticket['status'])}"
                    f"{_domain_badge_html(ticket['domain_flag'])}"
                )
                st.markdown(
                    f"**#{tid} · {html.escape(ticket['subject'])}** &nbsp; {badges_html}",
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"Customer: `{ticket['customer_email']}` · Area: **{ticket['product_area']}** · "
                    f"Replies: **{actual_replies}** · Tokens: `{ticket['synthesis_cost']}` · "
                    f"Last activity: {_format_timestamp(ticket['last_activity'])}"
                )
            with top_right:
                if st.button("Open Thread →", key=f"open_ticket_{tid}", use_container_width=True):
                    _navigate_to("Ticket Detail", ticket_id=tid)

            if ticket["ai_summary"]:
                st.markdown(
                    f'<div class="tta-summary-box"><strong>AI Summary:</strong> '
                    f'{html.escape(ticket["ai_summary"])}</div>',
                    unsafe_allow_html=True,
                )

            if preview:
                snippet = " ".join(str(preview["message"]).split())
                if len(snippet) > 180:
                    snippet = snippet[:177] + "..."
                sender_pill = _sender_badge_html(preview["sender_type"])
                ts_label = _format_timestamp(preview["created_at"])
                st.markdown(
                    f'<div class="tta-reply-preview"><strong>Latest reply</strong> '
                    f'{sender_pill} <span class="tta-subtle">· {html.escape(ts_label)}</span>'
                    f'<div class="tta-msg-body">{html.escape(snippet)}</div></div>',
                    unsafe_allow_html=True,
                )


@st.fragment(run_every=LIVE_POLL_SECONDS)
def _render_tickets_feed_live() -> None:
    _render_tickets_feed_body()


def render_tickets_page() -> None:
    """Render systematic ticket queue with filters outside the live polling zone."""
    st.subheader("Ticket Queue")

    c_search, c_status, c_priority, c_area, c_sort = st.columns([2.2, 1.0, 1.1, 1.2, 1.5])
    with c_search:
        st.text_input(
            "Search",
            key="tickets_search_query",
            placeholder="Subject, email, summary, or reply...",
        )
    with c_status:
        st.selectbox("Status", ("All", *db.VALID_STATUSES), key="tickets_status_filter")
    with c_priority:
        st.selectbox("Priority", ("All", *db.VALID_PRIORITIES), key="tickets_priority_filter")
    with c_area:
        st.selectbox("Area", ("All", *db.VALID_PRODUCT_AREAS), key="tickets_area_filter")
    with c_sort:
        st.selectbox(
            "Sort By",
            ("Last Activity (Newest)", "Priority (Highest First)", "Ticket ID (Newest)"),
            key="tickets_sort_mode",
        )

    if st.session_state.get("live_refresh", True):
        _render_tickets_feed_live()
    else:
        _render_tickets_feed_body()


# ---------------------------------------------------------------------------
# Page 2: Ticket Detail (Live Thread + Non-Interrupting Reply Composer)
# ---------------------------------------------------------------------------

def _render_ticket_detail_live_body() -> None:
    """Render live ticket triage metadata and full chronological reply thread."""
    selected_id = st.session_state.get("selected_ticket_id")
    if selected_id is None:
        return

    ticket = db.get_ticket(int(selected_id))
    if ticket is None:
        st.error(f"Ticket #{selected_id} was not found.")
        return

    replies = db.get_replies_for_ticket(ticket["id"])
    live_enabled = st.session_state.get("live_refresh", True)

    head_left, head_right = st.columns([3.8, 1.2])
    with head_left:
        st.markdown(f"### #{ticket['id']}: {ticket['subject']}")
        st.caption(
            f"Customer: `{ticket['customer_email']}` · Area: **{ticket['product_area']}** · "
            f"Created: {_format_timestamp(ticket['created_at'])}"
        )
    with head_right:
        if ticket["status"] == "Open":
            if st.button("Close Ticket", key=f"close_btn_{ticket['id']}", use_container_width=True):
                services.close_ticket(ticket["id"])
                st.session_state["detail_flash"] = ("info", f"Ticket #{ticket['id']} marked as Closed.")
                st.rerun(scope="app")
        else:
            if st.button("Reopen Ticket", key=f"reopen_btn_{ticket['id']}", type="primary", use_container_width=True):
                try:
                    services.reopen_ticket(ticket["id"])
                    st.session_state["detail_flash"] = ("success", f"Ticket #{ticket['id']} reopened.")
                    st.rerun(scope="app")
                except services.DuplicateTicketError as exc:
                    st.error(str(exc))

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        st.markdown(f"**Status**<br>{_status_badge_html(ticket['status'])}", unsafe_allow_html=True)
    with m2:
        st.markdown(
            f"**Priority**<br>{_priority_badges_html(ticket['priority'], ticket['priority_overridden'])}",
            unsafe_allow_html=True,
        )
    with m3:
        st.markdown(f"**Domain**<br>{_domain_badge_html(ticket['domain_flag'])}", unsafe_allow_html=True)
    with m4:
        st.markdown(f"**Replies**<br>`{len(replies)}` total", unsafe_allow_html=True)
    with m5:
        st.markdown(f"**Synthesis Cost**<br>`{ticket['synthesis_cost']}` tokens", unsafe_allow_html=True)

    summary_text = ticket["ai_summary"] or "No summary yet."
    st.markdown(
        f'<div class="tta-summary-box"><strong>AI Triage Summary:</strong> '
        f'{html.escape(summary_text)}</div>',
        unsafe_allow_html=True,
    )
    if ticket["ai_reason"]:
        st.caption(f"LLM Reason: {ticket['ai_reason']}")
    if ticket["priority_overridden"] and ticket["override_reason"]:
        st.warning(f"Safety-net override active: {ticket['override_reason']}")

    st.divider()
    st.markdown(f"#### Conversation Thread ({len(replies)} replies)")
    st.caption(_sync_caption(live_enabled))

    if not replies:
        st.info("No replies recorded for this ticket yet.")
        return

    total = len(replies)
    for idx, reply in enumerate(replies, start=1):
        role = "user" if reply["sender_type"] == "Customer" else "assistant"
        sender_badge = _sender_badge_html(reply["sender_type"])
        latest_badge = (
            _badge_html("Latest", ("rgba(234, 179, 8, 0.18)", "#eab308", "rgba(234, 179, 8, 0.45)"))
            if idx == total
            else ""
        )
        ts_label = _format_timestamp(reply["created_at"])

        with st.chat_message(role):
            st.markdown(
                f"<strong>Reply #{idx}</strong> · {sender_badge}{latest_badge} "
                f"<span class='tta-subtle'>· {html.escape(ts_label)}</span>",
                unsafe_allow_html=True,
            )
            _render_message_text(reply["message"])


@st.fragment(run_every=LIVE_POLL_SECONDS)
def _render_ticket_detail_live_fragment() -> None:
    _render_ticket_detail_live_body()


def render_ticket_detail_page() -> None:
    """Render ticket selector, live thread fragment, and persistent reply composer."""
    st.subheader("Ticket Detail & Real-Time Thread")

    tickets = db.list_tickets()
    if not tickets:
        st.info("No tickets yet. Create one or load demo tickets from the sidebar.")
        return

    ticket_map = {t["id"]: t for t in tickets}
    ticket_ids = list(ticket_map.keys())
    default_id = st.session_state.get("selected_ticket_id")
    default_index = ticket_ids.index(default_id) if default_id in ticket_map else 0

    selected_id = st.selectbox(
        "Active Ticket",
        options=ticket_ids,
        index=default_index,
        format_func=lambda tid: (
            f"#{tid} | [{ticket_map[tid]['priority']}] "
            f"{ticket_map[tid]['subject']} ({ticket_map[tid]['status']} · {ticket_map[tid]['reply_count']} replies)"
        ),
    )
    st.session_state["selected_ticket_id"] = selected_id

    if st.session_state.get("live_refresh", True):
        _render_ticket_detail_live_fragment()
    else:
        _render_ticket_detail_live_body()

    st.divider()
    flash = st.session_state.pop("detail_flash", None)
    if flash:
        kind, msg = flash
        if kind == "success":
            st.success(msg)
        elif kind == "warning":
            st.warning(msg)
        else:
            st.info(msg)

    st.markdown("#### Send Reply")
    with st.form("add_reply_form", clear_on_submit=True):
        sender_type = st.radio(
            "Sender Type",
            options=db.VALID_SENDER_TYPES,
            horizontal=True,
            help=(
                "Customer replies re-run AI triage and reopen Closed tickets. "
                "Agent replies skip AI synthesis to save tokens and prevent priority drift."
            ),
        )
        reply_message = st.text_area(
            "Message",
            height=115,
            placeholder="Write a customer or agent reply...",
        )
        submit_reply = st.form_submit_button("Send Reply", type="primary")

    if submit_reply:
        try:
            outcome = services.add_reply(
                ticket_id=int(selected_id),
                sender_type=sender_type,
                message=reply_message,
            )
        except (services.TicketServiceError, ValueError) as exc:
            st.error(str(exc))
            return

        updated = outcome["ticket"]
        if outcome["reopened"] and outcome.get("ai_failed"):
            st.session_state["detail_flash"] = (
                "warning",
                f"Reply added and Closed ticket reopened, but AI synthesis failed — fallback/safety-net priority is {updated['priority']}.",
            )
        elif outcome["reopened"]:
            st.session_state["detail_flash"] = (
                "success",
                f"Customer reply added, Closed ticket reopened, and priority updated to {updated['priority']}.",
            )
        elif outcome["ai_ran"] and outcome.get("ai_failed"):
            st.session_state["detail_flash"] = (
                "warning",
                f"Customer reply saved, but AI synthesis failed — priority is {updated['priority']}.",
            )
        elif outcome["ai_ran"]:
            st.session_state["detail_flash"] = (
                "success",
                f"Customer reply added. AI updated priority to {updated['priority']}.",
            )
        else:
            st.session_state["detail_flash"] = (
                "info",
                "Agent reply added (AI synthesis skipped to save tokens and prevent priority drift).",
            )
        st.rerun(scope="app")


# ---------------------------------------------------------------------------
# Page 3: Live Replies Feed (Global Real-Time Reply Stream)
# ---------------------------------------------------------------------------

def _render_live_replies_feed_body() -> None:
    """Render newest-first real-time reply stream across all tickets."""
    sender_filter = st.session_state.get("replies_sender_filter", "All")
    ticket_filter = st.session_state.get("replies_ticket_filter")
    search_query = st.session_state.get("replies_search_query", "")
    limit = int(st.session_state.get("replies_limit", 100))
    live_enabled = st.session_state.get("live_refresh", True)

    replies = db.list_recent_replies(
        limit=limit,
        sender_type=sender_filter,
        ticket_id=ticket_filter,
        search_query=search_query,
    )

    st.caption(f"Showing **{len(replies)}** recent reply(s) newest-first · {_sync_caption(live_enabled)}")
    if not replies:
        st.info("No replies match the current filters.")
        return

    for item in replies:
        with st.container(border=True):
            top_left, top_right = st.columns([4.5, 1.1])
            with top_left:
                badges = (
                    f"{_sender_badge_html(item['sender_type'])}"
                    f"{_priority_badges_html(item['ticket_priority'], item['priority_overridden'])}"
                    f"{_status_badge_html(item['ticket_status'])}"
                )
                st.markdown(
                    f"**Reply #{item['reply_id']}** on **Ticket #{item['ticket_id']}: "
                    f"{html.escape(item['ticket_subject'])}** &nbsp; {badges}",
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"Customer: `{item['customer_email']}` · Area: **{item['product_area']}** · "
                    f"Posted: {_format_timestamp(item['created_at'])}"
                )
            with top_right:
                if st.button(
                    "Open Thread →",
                    key=f"reply_feed_open_{item['reply_id']}",
                    use_container_width=True,
                ):
                    _navigate_to("Ticket Detail", ticket_id=item["ticket_id"])

            _render_message_text(item["message"])


@st.fragment(run_every=LIVE_POLL_SECONDS)
def _render_live_replies_feed_live() -> None:
    _render_live_replies_feed_body()


def render_live_replies_page() -> None:
    """Render global real-time reply monitor with filters."""
    st.subheader("Live Replies Stream")
    st.caption("Real-time feed of every Customer and Agent reply across all support tickets.")

    tickets = db.list_tickets()
    ticket_options: list[int | None] = [None] + [t["id"] for t in tickets]
    ticket_labels = {t["id"]: f"#{t['id']} · {t['subject']}" for t in tickets}

    c_search, c_sender, c_ticket, c_limit = st.columns([2.2, 1.1, 2.0, 0.9])
    with c_search:
        st.text_input(
            "Search Replies",
            key="replies_search_query",
            placeholder="Message text, subject, or email...",
        )
    with c_sender:
        st.selectbox("Sender", ("All", *db.VALID_SENDER_TYPES), key="replies_sender_filter")
    with c_ticket:
        st.selectbox(
            "Ticket",
            options=ticket_options,
            format_func=lambda tid: "All Tickets" if tid is None else ticket_labels.get(tid, f"#{tid}"),
            key="replies_ticket_filter",
        )
    with c_limit:
        st.selectbox("Show", (50, 100, 200), index=1, key="replies_limit")

    if st.session_state.get("live_refresh", True):
        _render_live_replies_feed_live()
    else:
        _render_live_replies_feed_body()


# ---------------------------------------------------------------------------
# Page 4: Create Ticket
# ---------------------------------------------------------------------------

def render_create_ticket_page() -> None:
    """Render the Create Ticket form and immediate triage result."""
    st.subheader("Create Support Ticket")
    st.caption(
        "Validates email format, checks Disify for disposable domains, stores the initial "
        "customer reply, and runs initial AI triage."
    )

    with st.form("create_ticket_form", clear_on_submit=False):
        c1, c2 = st.columns([2, 1])
        with c1:
            subject = st.text_input("Subject", placeholder="e.g., Charged twice for monthly plan")
        with c2:
            product_area = st.selectbox("Product Area", db.VALID_PRODUCT_AREAS)

        customer_email = st.text_input("Customer Email", placeholder="customer@company.com")
        initial_message = st.text_area(
            "Initial Customer Message",
            height=150,
            placeholder="Describe the customer's issue in detail...",
        )
        submitted = st.form_submit_button("Create Ticket", type="primary")

    if submitted:
        try:
            ticket = services.create_ticket(
                subject=subject,
                customer_email=customer_email,
                product_area=product_area,
                initial_message=initial_message,
            )
        except (
            validators.EmailValidationError,
            services.DuplicateTicketError,
            ValueError,
        ) as exc:
            st.error(str(exc))
            return

        st.session_state["selected_ticket_id"] = ticket["id"]
        st.success(
            f"Ticket #{ticket['id']} created at {_format_timestamp(ticket['created_at'])} "
            "and initial Customer reply recorded."
        )

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.markdown(f"**Domain Flag**<br>{_domain_badge_html(ticket['domain_flag'])}", unsafe_allow_html=True)
        with col2:
            st.markdown(
                f"**Priority**<br>{_priority_badges_html(ticket['priority'], ticket['priority_overridden'])}",
                unsafe_allow_html=True,
            )
        with col3:
            st.markdown(f"**Synthesis Cost**<br>`{ticket['synthesis_cost']}` tokens", unsafe_allow_html=True)
        with col4:
            st.markdown(f"**Created (IST)**<br>`{_format_timestamp(ticket['created_at'])}`", unsafe_allow_html=True)

        st.markdown(
            f'<div class="tta-summary-box"><strong>AI Summary:</strong> '
            f'{html.escape(ticket["ai_summary"])}</div>',
            unsafe_allow_html=True,
        )
        if ticket["priority_overridden"] and ticket["override_reason"]:
            st.warning(f"Safety-net applied: {ticket['override_reason']}")

        if st.button(f"Open Ticket #{ticket['id']} Thread →", type="primary"):
            _navigate_to("Ticket Detail", ticket_id=ticket["id"])


# ---------------------------------------------------------------------------
# Page 5: Notifications
# ---------------------------------------------------------------------------

def _render_notifications_feed_body() -> None:
    """Render simulated agent alert notifications newest-first."""
    priority_filter = st.session_state.get("notif_priority_filter", "All")
    live_enabled = st.session_state.get("live_refresh", True)

    notifications = db.list_notifications(limit=200)
    if priority_filter != "All":
        notifications = [n for n in notifications if n["priority"] == priority_filter]

    st.caption(
        f"Simulated alerts routed to `{services.DEFAULT_ASSIGNED_AGENT}` · "
        f"{len(notifications)} shown · {_sync_caption(live_enabled)}"
    )
    if not notifications:
        st.info("No agent notifications match the filter.")
        return

    for item in notifications:
        with st.container(border=True):
            top_left, top_right = st.columns([4.5, 1.1])
            with top_left:
                badge = _priority_badges_html(item["priority"])
                st.markdown(
                    f"{badge} **Ticket #{item['ticket_id']}: {html.escape(item['ticket_subject'])}**",
                    unsafe_allow_html=True,
                )
                st.caption(
                    f"Assigned: `{item['assigned_agent']}` · {_format_timestamp(item['created_at'])}"
                )
            with top_right:
                if st.button(
                    "Open Thread →",
                    key=f"notif_open_{item['id']}",
                    use_container_width=True,
                ):
                    _navigate_to("Ticket Detail", ticket_id=item["ticket_id"])

            _render_message_text(f"Snippet: {item['reply_snippet']}")


@st.fragment(run_every=LIVE_POLL_SECONDS)
def _render_notifications_feed_live() -> None:
    _render_notifications_feed_body()


def render_notifications_page() -> None:
    """Render Notifications view with priority filter."""
    st.subheader("Agent Notifications")
    st.selectbox("Filter by Priority", ("All", *db.VALID_PRIORITIES), key="notif_priority_filter")

    if st.session_state.get("live_refresh", True):
        _render_notifications_feed_live()
    else:
        _render_notifications_feed_body()


# ---------------------------------------------------------------------------
# Page 6: Metrics
# ---------------------------------------------------------------------------

def render_metrics_page() -> None:
    """Render token usage, reply counts, and priority breakdown for feasibility review."""
    st.subheader("Triage & Cost Metrics")
    metrics = db.get_metrics()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Tickets", metrics["total_tickets"])
    c2.metric("Total Replies", metrics["total_replies"])
    c3.metric("Total Tokens Used", f"{metrics['total_tokens']:,}")
    c4.metric("Avg Tokens / Ticket", f"{metrics['avg_tokens_per_ticket']:.1f}")

    st.markdown("#### Tickets by Priority")
    priority_rows = [
        {"Priority": p, "Tickets": metrics["by_priority"][p]}
        for p in ("Urgent", "High", "Medium", "Low")
    ]
    st.bar_chart(data=priority_rows, x="Priority", y="Tickets")

    col_p, col_r = st.columns(2)
    with col_p:
        st.markdown("#### Priority Breakdown")
        st.table(priority_rows)
    with col_r:
        st.markdown("#### Replies by Sender")
        sender_rows = [
            {"Sender": s, "Replies": metrics["replies_by_sender"][s]}
            for s in db.VALID_SENDER_TYPES
        ]
        st.table(sender_rows)

    st.markdown("#### Scale Feasibility Note")
    est_1k = round(metrics["avg_tokens_per_ticket"] * 1000)
    st.caption(
        f"At the current average of {metrics['avg_tokens_per_ticket']:.1f} tokens/ticket, "
        f"1,000 triaged tickets consume approximately {est_1k:,} tokens."
    )


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def main() -> None:
    """Configure workspace layout, apply pending navigation, and render active page."""
    st.set_page_config(
        page_title="Ticket Triage Assistant",
        page_icon="🎫",
        layout="wide",
    )
    db.init_db()
    _inject_styles()

    # Apply programmatic navigation before rendering the sidebar radio widget.
    if "pending_page" in st.session_state:
        st.session_state["active_page"] = st.session_state.pop("pending_page")
    if "active_page" not in st.session_state:
        st.session_state["active_page"] = "Tickets"

    provider, model_name, configured = _provider_status_summary()

    st.sidebar.title("🎫 Triage Console")
    if configured:
        st.sidebar.success(f"LLM: `{provider}` · `{model_name}`")
    else:
        st.sidebar.warning(f"LLM: `{provider}` (No API key — fallback mode)")

    selected_page = st.sidebar.radio(
        "Workspace",
        options=PAGE_NAMES,
        key="active_page",
    )

    st.sidebar.divider()
    metrics = db.get_metrics()
    st.sidebar.caption(
        f"Tickets: {metrics['total_tickets']} ({metrics['by_status']['Open']} open) · "
        f"Replies: {metrics['total_replies']}"
    )
    if st.sidebar.button("Seed Demo Tickets", use_container_width=True):
        inserted = seed_data.seed_database(use_live=False)
        if inserted:
            st.sidebar.success(f"Seeded {inserted} demo tickets.")
        else:
            st.sidebar.info("Demo tickets are already present.")
        st.rerun(scope="app")

    top_title, top_live, top_refresh = st.columns([3.8, 1.4, 0.9])
    with top_title:
        st.title("Ticket Triage Assistant")
    with top_live:
        st.toggle("Live auto-refresh (3s)", value=True, key="live_refresh")
    with top_refresh:
        if st.button("🔄 Refresh", use_container_width=True):
            st.rerun(scope="app")

    if st.session_state.get("live_refresh", True):
        _render_overview_strip_live()
    else:
        _render_overview_strip_body()

    st.divider()

    if selected_page == "Tickets":
        render_tickets_page()
    elif selected_page == "Ticket Detail":
        render_ticket_detail_page()
    elif selected_page == "Live Replies":
        render_live_replies_page()
    elif selected_page == "Create Ticket":
        render_create_ticket_page()
    elif selected_page == "Notifications":
        render_notifications_page()
    else:
        render_metrics_page()


if __name__ == "__main__":
    main()
