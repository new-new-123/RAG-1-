# history_extractor.py (with timeline plotting)
import re
from typing import List, Dict
from dateutil import parser as dateparser
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import datetime as _dt
import os

def extract_events_from_text(text: str) -> List[Dict]:
    if not text:
        return []
    events = []
    pieces = re.split(r'[;；。\n\\]|\-\-|\|', text)
    for p in pieces:
        p = p.strip()
        if not p:
            continue
        dates = re.findall(r"(\d{4}[\-/]\d{1,2}[\-/]\d{1,2})", p)
        ev = {'text': p, 'date': None}
        if dates:
            try:
                ev['date'] = dateparser.parse(dates[0]).strftime('%Y-%m-%d')
            except Exception:
                ev['date'] = dates[0]
        else:
            m = re.search(r"(\d+)\s*(天|日|周|月|年)", p)
            if m:
                ev['date'] = f"~{m.group(1)}{m.group(2)}前"
        events.append(ev)
    def sort_key(e):
        if not e.get('date'): return '~~~~~'
        return e['date']
    events.sort(key=sort_key)
    return events

def build_timeline_text(events: List[Dict]) -> str:
    lines = []
    for e in events:
        d = e.get('date') or ''
        lines.append(f"{d} — {e.get('text')}")
    return '\n'.join(lines)

def plot_timeline(events: List[Dict], out_file: str):
    """Create a simple horizontal timeline plot. events with concrete dates will be plotted; relative dates ignored."""
    # Filter events with parsable dates of format YYYY-MM-DD
    dated = []
    for e in events:
        d = e.get('date')
        if not d or str(d).startswith('~'):
            continue
        try:
            dt = dateparser.parse(d)
            dated.append((dt, e.get('text')))
        except Exception:
            continue
    if not dated:
        # create a placeholder image indicating no absolute dates
        fig, ax = plt.subplots(figsize=(8,2))
        ax.text(0.5, 0.5, 'No absolute dates found to plot timeline', ha='center', va='center')
        ax.axis('off')
        fig.savefig(out_file, bbox_inches='tight')
        plt.close(fig)
        return out_file
    # sort by date
    dated.sort(key=lambda x: x[0])
    dates = [d for d,_ in dated]
    labels = [l for _,l in dated]
    fig, ax = plt.subplots(figsize=(10, max(2, len(labels)*0.5)))
    y = list(range(len(dates)))
    ax.hlines(y, [mdates.date2num(d) for d in dates], [mdates.date2num(d) for d in dates], linewidth=2)
    ax.plot([mdates.date2num(d) for d in dates], y, 'o')
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.xaxis.set_major_locator(mdates.AutoDateLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    fig.autofmt_xdate(rotation=45)
    plt.tight_layout()
    fig.savefig(out_file, bbox_inches='tight')
    plt.close(fig)
    return out_file
