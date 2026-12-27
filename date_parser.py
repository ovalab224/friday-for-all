"""date_parser.py - Robust English & Hinglish Relative and Absolute Date/Time Parser.

Parses expressions like:
- "in 10 seconds", "in 5 minutes", "in 2 hours", "in 5 days", "in 1 week"
- "10 second baad", "5 minute me", "2 ghante baad", "5 din baad", "1 hafte baad"
- "tomorrow at 5 pm", "tomorrow 9 am", "tonight at 8"
- "kal subah 9 baje", "kal shaam 6 baje", "aaj shaam 8 baje"
- "at 6:30 pm", "at 5 o'clock"
"""

import calendar
from datetime import date, datetime, timedelta
import re
from typing import Any, Dict, Optional, Tuple

LONG_REMINDER_THRESHOLD_SECONDS = 3600

_WEEKDAYS = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}
_MONTHS = {
    "january": 1, "jan": 1, "february": 2, "feb": 2, "march": 3, "mar": 3,
    "april": 4, "apr": 4, "may": 5, "june": 6, "jun": 6,
    "july": 7, "jul": 7, "august": 8, "aug": 8, "september": 9, "sep": 9, "sept": 9,
    "october": 10, "oct": 10, "november": 11, "nov": 11, "december": 12, "dec": 12,
}


def normalize_phonetic_time(text: str) -> str:
    """Normalize common Whisper speech-to-text phonetic slips and misspellings for dates and times."""
    if not text:
        return ""
    t = text.lower().strip()
    # Spelling / STT variants of "tomorrow"
    t = re.sub(r"\btom(?:m?[aeo]r+ow|orow|aro+)\b", "tomorrow", t)
    # "8 foot" / "8 foot here" -> "8 o'clock"
    t = re.sub(r"\b(\d{1,2})\s+foot(?:\s+here)?\b", r"\1 o'clock", t)
    # "at foot" -> "at 4"
    t = re.sub(r"\bat\s+foot\b", "at 4", t)
    # "to clock" / "too clock" -> "2 o'clock"
    t = re.sub(r"\b(?:to|too)\s+clock\b", "2 o'clock", t)
    # "sleeve mode" -> "sleep mode"
    t = re.sub(r"\bsleeve(?:\s+mode)?\b", "sleep mode", t)
    # Ordinal seconds mishearings from Whisper (e.g. "in 22nd" -> "in 20 seconds", "in 32nd" -> "in 30 seconds")
    t = re.sub(r"\bin\s+22nd\b", "in 20 seconds", t)
    t = re.sub(r"\bin\s+32nd\b", "in 30 seconds", t)
    t = re.sub(r"\bin\s+(\d+)nd\b", r"in \1 seconds", t)
    return t


def _format_display_date(d: date) -> str:
    """Format calendar date as 'DD/MM/YYYY (Weekday, Mon DD, YYYY)'."""
    return f"{d.strftime('%d/%m/%Y')} ({d.strftime('%A, %b %d, %Y')})"


def _infer_category_time_window(clean_lower: str) -> Optional[Tuple[int, int, str]]:
    """Predict default time & window only when the event category strongly implies one."""
    if re.search(r"\b(exam|exams|paper|papers|test|tests|quiz|viva|school|class|classes|lecture|lectures)\b", clean_lower):
        return (9, 0, "8:00 AM - 12:00 PM")
    if re.search(r"\bbreakfast\b", clean_lower):
        return (8, 30, "8:30 AM")
    if re.search(r"\blunch\b", clean_lower):
        return (13, 0, "1:00 PM")
    if re.search(r"\bdinner\b", clean_lower):
        return (20, 0, "8:00 PM")
    if re.search(r"\b(sleep|bedtime)\b", clean_lower):
        return (22, 0, "10:00 PM")
    return None


def _safe_month_day(year: int, month: int, day: int) -> Optional[date]:
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    max_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(day, max_day))


def _extract_calendar_date(clean_lower: str, now: datetime) -> Optional[Tuple[date, str]]:
    """Resolve explicit or relative calendar date references against `now`."""
    today = now.date()

    # 1. Day after tomorrow / parso (check BEFORE tomorrow/kal)
    if re.search(r"\b(day\s+after\s+tomorrow|parso)\b", clean_lower):
        return (today + timedelta(days=2), "day after tomorrow")

    # 2. Tomorrow / kal
    if re.search(r"\b(tomorrow|kal)\b", clean_lower):
        return (today + timedelta(days=1), "tomorrow")

    # 3. Today / aaj
    if re.search(r"\b(today|aaj)\b", clean_lower):
        return (today, "today")

    # 4. ISO YYYY-MM-DD
    m_iso = re.search(r"\b(20\d{2})-(\d{1,2})-(\d{1,2})\b", clean_lower)
    if m_iso:
        try:
            d = date(int(m_iso.group(1)), int(m_iso.group(2)), int(m_iso.group(3)))
            return (d, _format_display_date(d))
        except ValueError:
            pass

    # 5. Numeric DD/MM/YYYY or DD-MM-YYYY
    m_dmy = re.search(r"\b(\d{1,2})[/-](\d{1,2})[/-](20\d{2})\b", clean_lower)
    if m_dmy:
        try:
            d = date(int(m_dmy.group(3)), int(m_dmy.group(2)), int(m_dmy.group(1)))
            return (d, _format_display_date(d))
        except ValueError:
            pass

    # 6. "[N]th/1st/first of next month"
    m_nm = re.search(r"\b(?:(\d{1,2})(?:st|nd|rd|th)?|first)\s+(?:of\s+)?next\s+month\b", clean_lower)
    if m_nm:
        day_num = int(m_nm.group(1)) if m_nm.group(1) else 1
        ny, nm = (today.year + 1, 1) if today.month == 12 else (today.year, today.month + 1)
        d = _safe_month_day(ny, nm, day_num)
        if d:
            return (d, _format_display_date(d))

    # 7. Month-name date: "25th december", "25 dec", "december 25"
    month_pat = "|".join(_MONTHS.keys())
    m_mn1 = re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({month_pat})\b", clean_lower)
    m_mn2 = re.search(rf"\b({month_pat})\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", clean_lower)
    if m_mn1 or m_mn2:
        if m_mn1:
            day_num, mon_num = int(m_mn1.group(1)), _MONTHS[m_mn1.group(2)]
        else:
            mon_num, day_num = _MONTHS[m_mn2.group(1)], int(m_mn2.group(2))
        d = _safe_month_day(today.year, mon_num, day_num)
        if d and d < today:
            d = _safe_month_day(today.year + 1, mon_num, day_num)
        if d:
            return (d, _format_display_date(d))

    # 8. Weekday: "next Monday", "on Friday", "this Wednesday"
    wd_pat = "|".join(_WEEKDAYS.keys())
    m_wd = re.search(rf"\b(?:(next|this|on)\s+)?({wd_pat})\b", clean_lower)
    if m_wd:
        qual = m_wd.group(1) or ""
        target_wd = _WEEKDAYS[m_wd.group(2)]
        days_ahead = (target_wd - today.weekday()) % 7
        if days_ahead == 0 and qual != "this":
            days_ahead = 7
        d = today + timedelta(days=days_ahead)
        return (d, d.strftime("%A"))

    # 9. Day-of-month ordinal: "on 25th", "by the 25th", "25th of this month"
    m_ord = re.search(
        r"\b(?:on\s+(?:the\s+)?|by\s+(?:the\s+)?)(\d{1,2})(?:st|nd|rd|th)\b|\b(\d{1,2})(?:st|nd|rd|th)\s+of\s+(?:this\s+)?month\b",
        clean_lower,
    )
    if m_ord:
        raw_day = m_ord.group(1) or m_ord.group(2)
        if not re.search(rf"\bin\s+{raw_day}(?:st|nd|rd|th)\b", clean_lower):
            day_num = int(raw_day)
            d = _safe_month_day(today.year, today.month, day_num)
            if d and d < today:
                ny, nm = (today.year + 1, 1) if today.month == 12 else (today.year, today.month + 1)
                d = _safe_month_day(ny, nm, day_num)
            if d:
                return (d, _format_display_date(d))

    return None


def format_event_schedule(
    event_time_iso: Optional[str],
    time_mode: Optional[str] = None,
    content: str = "",
) -> str:
    """Format a stored event/reminder timestamp honoring explicit, predicted, and date-only modes."""
    if not event_time_iso:
        return ""
    try:
        dt = datetime.fromisoformat(str(event_time_iso))
    except Exception:
        return str(event_time_iso)

    disp = _format_display_date(dt.date())
    mode = (time_mode or "").strip().lower()
    if mode == "date_only":
        return disp
    if mode == "predicted":
        pred = _infer_category_time_window((content or "").lower())
        if pred:
            return f"{disp} (morning window {pred[2]})" if "8:00 AM - 12:00 PM" in pred[2] else f"{disp} (around {pred[2]})"
    t_str = dt.strftime("%I:%M %p").lstrip("0")
    return f"{disp} at {t_str}"


def parse_smart_datetime(expr: str, base_time: Optional[datetime] = None) -> Dict[str, Any]:
    """Parse relative dates, clock times, and category time predictions into structured metadata.

    Returns dict with:
        target_dt (datetime|None), resolved_date (YYYY-MM-DD|None),
        display_date (str|None), time_mode ('explicit'|'predicted'|'date_only'|'none'),
        predicted_window (str|None), duration_seconds (float|None), friendly (str|None).
    """
    none_res: Dict[str, Any] = {
        "target_dt": None,
        "resolved_date": None,
        "display_date": None,
        "time_mode": "none",
        "predicted_window": None,
        "duration_seconds": None,
        "friendly": None,
    }
    if not expr or not isinstance(expr, str):
        return none_res

    now = base_time or datetime.now()
    clean = normalize_phonetic_time(expr.strip().lower())

    def _build(
        target_dt: datetime,
        time_mode: str,
        friendly: str,
        predicted_window: Optional[str] = None,
    ) -> Dict[str, Any]:
        dur = max(0.0, (target_dt - now).total_seconds())
        return {
            "target_dt": target_dt,
            "resolved_date": target_dt.strftime("%Y-%m-%d"),
            "display_date": _format_display_date(target_dt.date()),
            "time_mode": time_mode,
            "predicted_window": predicted_window,
            "duration_seconds": dur,
            "friendly": friendly,
        }

    # 1. Relative seconds / minutes / hours -> always explicit short/medium delay
    m_sec = re.search(r"(?:(?:about|around|almost|roughly)\s+)?(\d+)\s*(?:seconds?|secs?|sec)\s*(?:baad|me|later)?", clean)
    if m_sec and any(k in clean for k in ["in ", "baad", "me", "later", "second", "sec", "about", "around"]):
        secs = int(m_sec.group(1))
        return _build(now + timedelta(seconds=secs), "explicit", f"in {secs} second{'s' if secs != 1 else ''}")

    m_min = re.search(r"(?:(?:about|around|almost|roughly)\s+)?(\d+)\s*(?:minutes?|mins?|min)\s*(?:baad|me|later)?", clean)
    if m_min and any(k in clean for k in ["in ", "baad", "me", "later", "minute", "min", "about", "around"]):
        mins = int(m_min.group(1))
        return _build(now + timedelta(minutes=mins), "explicit", f"in {mins} minute{'s' if mins != 1 else ''}")

    m_hr = re.search(r"(?:(?:about|around|almost|roughly)\s+)?(\d+)\s*(?:hours?|hrs?|hr|ghante|ghanta)\s*(?:baad|me|later)?", clean)
    if m_hr and any(k in clean for k in ["in ", "baad", "me", "later", "hour", "hr", "ghante", "ghanta", "about", "around"]):
        hrs = int(m_hr.group(1))
        return _build(now + timedelta(hours=hrs), "explicit", f"in {hrs} hour{'s' if hrs != 1 else ''}")

    # 2. Relative days / weeks
    m_day = re.search(r"(?:(?:about|around|almost|roughly)\s+)?(\d+)\s*(?:days?|din)\s*(?:baad|me|later)?", clean)
    if m_day and any(k in clean for k in ["in ", "baad", "me", "later", "day", "din", "about", "around"]):
        days = int(m_day.group(1))
        target_day = (now + timedelta(days=days)).date()
        clock = _extract_clock_time(clean)
        pred = None if clock else _infer_category_time_window(clean)
        if clock:
            target = datetime(target_day.year, target_day.month, target_day.day, clock[0], clock[1], 0)
            t_mode, window = "explicit", None
        elif pred:
            target = datetime(target_day.year, target_day.month, target_day.day, pred[0], pred[1], 0)
            t_mode, window = "predicted", pred[2]
        else:
            target = now + timedelta(days=days)
            t_mode, window = "date_only", None
        friendly = f"in {days} day{'s' if days != 1 else ''} ({target.strftime('%A, %b %d')})"
        return _build(target, t_mode, friendly, predicted_window=window)

    m_week = re.search(r"(?:(?:about|around|almost|roughly)\s+)?(\d+)\s*(?:weeks?|hafte|hafta)\s*(?:baad|me|later)?", clean)
    if m_week and any(k in clean for k in ["in ", "baad", "me", "later", "week", "hafte", "hafta", "about", "around"]):
        weeks = int(m_week.group(1))
        target = now + timedelta(weeks=weeks)
        friendly = f"in {weeks} week{'s' if weeks != 1 else ''} ({target.strftime('%A, %b %d')})"
        return _build(target, "date_only", friendly)

    # 3. Tonight / aaj shaam (explicit evening default)
    if "tonight" in clean or "aaj shaam" in clean:
        target_date = now.date()
        target_time = _extract_clock_time(clean) or (20, 0)
        try:
            target = datetime(target_date.year, target_date.month, target_date.day, target_time[0], target_time[1], 0)
        except ValueError:
            return none_res
        if target <= now:
            target = target + timedelta(days=1)
        formatted_time = target.strftime("%I:%M %p").lstrip("0")
        return _build(target, "explicit", f"tonight at {formatted_time}")

    # 4. Calendar dates (tomorrow, kal, day after tomorrow, parso, today, weekdays, 1st of next month, 25th, ISO/DMY)
    cal = _extract_calendar_date(clean, now)
    if cal is not None:
        cal_date, rel_label = cal
        clock = _extract_clock_time(clean)
        if clock:
            try:
                target = datetime(cal_date.year, cal_date.month, cal_date.day, clock[0], clock[1], 0)
            except ValueError:
                return none_res
            formatted_time = target.strftime("%I:%M %p").lstrip("0")
            if rel_label in ("tomorrow", "today", "day after tomorrow"):
                friendly = f"{rel_label} at {formatted_time}"
            else:
                friendly = f"on {_format_display_date(cal_date)} at {formatted_time}"
            return _build(target, "explicit", friendly)

        pred = _infer_category_time_window(clean)
        if pred:
            hr, mn, window = pred
            target = datetime(cal_date.year, cal_date.month, cal_date.day, hr, mn, 0)
            disp = _format_display_date(cal_date)
            friendly = f"on {disp} ({window})"
            return _build(target, "predicted", friendly, predicted_window=window)

        # Unsure time -> date_only at start-of-day (00:00:00) without fabricating a clock time
        target = datetime(cal_date.year, cal_date.month, cal_date.day, 0, 0, 0)
        disp = _format_display_date(cal_date)
        return _build(target, "date_only", f"on {disp}")

    # 5. Bare clock time today: "at 5 pm", "5 baje", "7.25pm"
    clock_time = _extract_clock_time(clean)
    if clock_time:
        hr, mn = clock_time
        try:
            target = datetime(now.year, now.month, now.day, hr, mn, 0)
        except ValueError:
            return none_res
        if target <= now:
            target = target + timedelta(days=1)
            formatted_time = target.strftime("%I:%M %p").lstrip("0")
            return _build(target, "explicit", f"tomorrow at {formatted_time}")
        formatted_time = target.strftime("%I:%M %p").lstrip("0")
        return _build(target, "explicit", f"today at {formatted_time}")

    return none_res


def parse_time_expression(expr: str, base_time: Optional[datetime] = None) -> Optional[Tuple[datetime, str]]:
    """Parse relative or informal time expression into (datetime_obj, human_friendly_description).

    Returns None if no time could be parsed.
    """
    res = parse_smart_datetime(expr, base_time=base_time)
    if res["target_dt"] is None or not res["friendly"]:
        return None
    return (res["target_dt"], res["friendly"])


def _extract_clock_time(text: str) -> Optional[Tuple[int, int]]:
    """Helper to extract hour and minute from clock expressions."""
    # 1. 12-hour format: e.g. 5:30 pm, 5 pm, 9:15 am, 9 am, 7.25pm
    m_12h = re.search(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)\b", text, re.IGNORECASE)
    if m_12h:
        hr = int(m_12h.group(1))
        mn = int(m_12h.group(2) or 0)
        period = m_12h.group(3).lower()
        if not (1 <= hr <= 12 and 0 <= mn <= 59):
            return None
        if period == "pm" and hr < 12:
            hr += 12
        elif period == "am" and hr == 12:
            hr = 0
        return (hr, mn)

    # 2. Hinglish "X baje" with subah/shaam/dopahar/raat: e.g. "5 baje", "7.30 baje"
    m_baje = re.search(r"\b(\d{1,2})(?:[:.](\d{2}))?\s*baje\b", text, re.IGNORECASE)
    if m_baje:
        hr = int(m_baje.group(1))
        mn = int(m_baje.group(2) or 0)
        if not (0 <= hr <= 23 and 0 <= mn <= 59):
            return None
        if any(k in text for k in ["shaam", "sham", "raat", "dopahar", "evening", "night", "afternoon"]):
            if hr < 12:
                hr += 12
        return (hr, mn)

    # 3. "at X" e.g. "at 5", "at 8", "at 8:30", "at 7.25" (exclude date ordinals like "at 25th")
    m_at = re.search(r"\bat\s+(\d{1,2})(?!(?:st|nd|rd|th)\b)(?:[:.](\d{2}))?\s*(am|pm)?\b", text, re.IGNORECASE)
    if m_at:
        hr = int(m_at.group(1))
        mn = int(m_at.group(2) or 0)
        period = (m_at.group(3) or "").lower()
        if not (0 <= hr <= 23 and 0 <= mn <= 59):
            return None
        if period == "pm" and hr < 12:
            hr += 12
        elif period == "am" and hr == 12:
            hr = 0
        elif any(k in text for k in ["tonight", "evening", "shaam", "sham", "night", "pm"]):
            if hr < 12:
                hr += 12
        return (hr, mn)

    # 4. "X o'clock" e.g. "8 o'clock", "5 o'clock"
    m_oclock = re.search(r"\b(\d{1,2})\s*o'?clock\b", text, re.IGNORECASE)
    if m_oclock:
        hr = int(m_oclock.group(1))
        if not (1 <= hr <= 12):
            return None
        if any(k in text for k in ["tonight", "evening", "shaam", "sham", "night", "pm"]):
            if hr < 12:
                hr += 12
        return (hr, 0)

    # 5. Bare hour response in slot-filling: e.g. "8", "8:00", "8.25", "8 pm"
    m_bare = re.search(r"^(?:at\s+)?(\d{1,2})(?:[:.](\d{2}))?\s*(am|pm)?$", text.strip(), re.IGNORECASE)
    if m_bare:
        hr = int(m_bare.group(1))
        mn = int(m_bare.group(2) or 0)
        period = (m_bare.group(3) or "").lower()
        if period:
            if not (1 <= hr <= 12 and 0 <= mn <= 59):
                return None
            if period == "pm" and hr < 12:
                hr += 12
            elif period == "am" and hr == 12:
                hr = 0
        else:
            if not (0 <= hr <= 23 and 0 <= mn <= 59):
                return None
        return (hr, mn)

    return None


def extract_reminder_details(text: str, base_time: Optional[datetime] = None) -> Optional[Tuple[str, datetime, str]]:
    """Extract (task_description, target_datetime, friendly_time_string) from spoken reminder requests.

    Handles phrases like:
    - "remind me to go to play in 30 seconds" -> ("go to play", dt, "in 30 seconds")
    - "set a reminder to call mom in 10 minutes" -> ("call mom", dt, "in 10 minutes")
    - "kal subah 9 baje yaad dilana meeting hai" -> ("meeting hai", dt, "tomorrow at 9:00 AM")
    - "5 din baad yaad dilana math exam" -> ("math exam", dt, "in 5 days (...)")

    Returns None if text does not describe a valid reminder request with a parseable time.
    """
    if not text:
        return None

    clean = text.strip()
    lower = clean.lower()

    # 1. Verify that the query has reminder intent or relative timing intent
    has_reminder_trigger = bool(
        re.search(r"\b(remind(\s+me)?|reminder|reminders|yaad\s+dila(na|o)?|alert\s+me|notify\s+me)\b", lower)
    )

    # 2. Extract timestamp
    parsed = parse_time_expression(clean, base_time=base_time)
    if not parsed:
        return None

    target_dt, friendly_time = parsed

    # 3. If there is no explicit reminder trigger, check if it's an exam/meeting event
    if not has_reminder_trigger:
        has_event_trigger = bool(
            re.search(r"\b(exam|exams|paper|test|quiz|viva|interview|meeting|appointment|doctor|flight|bill|form|deadline)\b", lower)
        )
        if not has_event_trigger:
            return None

    # 4. Extract clean task description by removing wake word, reminder verbs, and time expressions
    task = clean
    # Strip wake word
    task = re.sub(r"^(hey|hi|hello)?\s*(jarvis|friday)[,:]?\s*", "", task, flags=re.IGNORECASE)
    # Strip conversational politeness
    task = re.sub(r"^(please|can you|could you|kindly|just)\s+", "", task, flags=re.IGNORECASE)

    # Strip reminder commands
    task = re.sub(
        r"^.*?\b(?:set\s+(?:a\s+)?reminder(?:\s+(?:to|for|about))?|remind\s+me(?:\s+(?:to|for|about))?|alert\s+me(?:\s+(?:to|for))?|notify\s+me(?:\s+(?:to|for))?)\s*",
        "",
        task,
        flags=re.IGNORECASE,
    )
    task = re.sub(r"\b(yaad\s+dila(na|o)?(\s+ki)?|yaad\s+rakhna)\b", "", task, flags=re.IGNORECASE)

    # Remove the time substring
    # Try removing matched relative time pattern
    time_strip_patterns = [
        r"\b(?:in\s+)?(?:(?:about|around|almost|roughly)\s+)?\d+\s*(?:seconds?|secs?|sec)\s*(?:baad|me|later)?\b",
        r"\b(?:in\s+)?(?:(?:about|around|almost|roughly)\s+)?\d+\s*(?:minutes?|mins?|min)\s*(?:baad|me|later)?\b",
        r"\b(?:in\s+)?(?:(?:about|around|almost|roughly)\s+)?\d+\s*(?:hours?|hrs?|hr|ghante|ghanta)\s*(?:baad|me|later)?\b",
        r"\b(?:in\s+)?(?:(?:about|around|almost|roughly)\s+)?\d+\s*(?:days?|din)\s*(?:baad|me|later)?\b",
        r"\b(?:in\s+)?(?:(?:about|around|almost|roughly)\s+)?\d+\s*(?:weeks?|hafte|hafta)\s*(?:baad|me|later)?\b",
        r"\b(?:day\s+after\s+(?:tomorrow|tom[aeo]r+ow)|parso)\b",
        r"\b(?:tomorrow|tom[aeo]r+ow|kal|today|aaj|tonight)\s*(?:at\s+)?\d{1,2}(?:[:.]\d{2})?\s*(?:am|pm|baje|o'?clock)?\b",
        r"\b(?:kal|tomorrow|tom[aeo]r+ow)\s*(?:subah|shaam|sham|dopahar|raat|morning|evening|night)\s*(?:\d{1,2}(?:[:.]\d{2})?\s*(?:am|pm|baje)?)?\b",
        r"\b(?:on\s+)?(?:next|this)?\s*(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
        r"\b(?:on\s+(?:the\s+)?)?(?:\d{1,2}(?:st|nd|rd|th)|first)\s+(?:of\s+)?next\s+month\b",
        r"\b(?:on\s+(?:the\s+)?)?\d{1,2}(?:st|nd|rd|th)(?:\s+of\s+this\s+month)?\b",
        r"\bat\s+\d{1,2}(?:[:.]\d{2})?\s*(?:am|pm)?\b",
        r"\b\d{1,2}(?:[:.]\d{2})?\s*(?:am|pm)\b",
        r"\b(?:tomorrow|tom[aeo]r+ow|kal|tonight|today|aaj)\b",
    ]
    for pat in time_strip_patterns:
        task = re.sub(pat, "", task, flags=re.IGNORECASE)

    # Strip residual connecting prepositions and whitespace
    task = re.sub(r"^(to|for|about|that|ki)\s+", "", task.strip(), flags=re.IGNORECASE)
    task = re.sub(r"\s+(to|for|about|in|at|on)$", "", task.strip(), flags=re.IGNORECASE)
    task = task.strip().strip(".?!,;:").strip()

    # Fallback to general description if task was completely stripped
    if not task or len(task) < 2:
        task = "your reminder"

    return (task.strip(), target_dt, friendly_time)
