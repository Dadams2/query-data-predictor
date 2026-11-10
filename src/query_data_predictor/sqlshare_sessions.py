"""Timestamped SQLShare sessions, built with the SDSS session definition.

The public release (Jain et al., SIGMOD 2016) has no owner, time or session id.
Lai et al. (EDBT 2023) published a version of the log with an owner and start
and end time for each of 21,843 successful statements
(`scripts/download_sqlshare_sessions.sh`). Their own `sid` is not a clean
sessionization: some sessions mix owners, and some span gaps of months.

We rebuild sessions as SDSS does (Singh et al.; Raddick et al.): the ordered
statements of one user, with a new session after a gap of more than 30 minutes
between start times. SQLShare required a login, so the owner stands in for the
client IP.

Owners in this log are emails or account names; the release names the same
schemas by number. A statement found in the release (same text once schema
names are blanked) aligns its schema names with the release's, and each schema
takes the release id it aligns with most often. Statements are rewritten with
release ids, so `sqlshare.read_select` and the released tables apply. Schemas
with no release id get a pseudonym, so no email leaves this module.

    python -m query_data_predictor.sqlshare_sessions --output data/sqlshare/sessions-sdss30
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import logging
from pathlib import Path
import re
import sys

import pandas as pd

from . import sqlshare as s

logger = logging.getLogger(__name__)

GAP_MINUTES = 30
NAME = re.compile(r'\[([^\]]+)\]\.\[([^\]]+)\]')
TIME_FORMAT = '%m/%d/%Y %I:%M:%S %p'


def pseudonym(schema: str) -> str:
    return 'x' + hashlib.sha256(schema.encode()).hexdigest()[:10]


def blank(sql: str) -> str:
    """Statement text with schema names removed, whitespace collapsed, lower-cased."""
    return re.sub(r'\s+', ' ', NAME.sub(lambda m: f'[].[{m.group(2)}]', sql)).strip().lower()


def load(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, usecols=['id', 'Owner', 'time_start', 'time_end', 'status', 'Query'])
    for c in ('time_start', 'time_end'):
        d[c] = pd.to_datetime(d[c], format=TIME_FORMAT)
    return d.rename(columns={'id': 'lai_id', 'Owner': 'owner', 'Query': 'statement'})


def match_release(log: pd.DataFrame, release: list[str]) -> tuple[pd.Series, dict[str, str], dict]:
    """(release index per row or NA, schema -> release id, counts).

    Repeated texts are matched in order: the k-th time a text is run is the k-th
    copy of it in the release.
    """
    slots: dict[str, list[int]] = defaultdict(list)
    for i, sql in enumerate(release):
        slots[blank(sql)].append(i)
    used: Counter = Counter()
    votes: dict[str, Counter] = defaultdict(Counter)
    index = pd.Series(pd.NA, index=log.index, dtype='Int64')
    for row in log.sort_values(['time_start', 'lai_id']).itertuples():
        key = blank(row.statement)
        if used[key] >= len(slots.get(key, ())):
            continue
        i = slots[key][used[key]]
        used[key] += 1
        index[row.Index] = i
        ours, theirs = NAME.findall(row.statement), NAME.findall(release[i])
        for (a, _), (b, _) in zip(ours, theirs):
            votes[a.lower()][b.lower()] += 1
    ids = {a: v.most_common(1)[0][0] for a, v in votes.items()}
    agree = sum(v.most_common(1)[0][1] for v in votes.values())
    counts = dict(matched=int(index.notna().sum()), schemas_mapped=len(ids),
                  schema_alignment_agreement=round(agree / max(1, sum(sum(v.values()) for v in votes.values())), 4))
    return index, ids, counts


def rename(sql: str, ids: dict[str, str]) -> str:
    def sub(m: re.Match) -> str:
        a = m.group(1).lower()
        return f'[{ids.get(a, pseudonym(a))}].[{m.group(2)}]'
    return NAME.sub(sub, sql)


def sessionize(log: pd.DataFrame, gap_minutes: float = GAP_MINUTES) -> pd.DataFrame:
    """Adds session_id, local_rank (1-based) and gap_s (seconds since the user's previous statement)."""
    d = log.sort_values(['user', 'time_start', 'lai_id']).copy()
    gap = d.groupby('user').time_start.diff()
    d['gap_s'] = gap.dt.total_seconds()
    new = gap.isna() | (gap > pd.Timedelta(minutes=gap_minutes))
    d['session_id'] = new.cumsum() - 1
    d['local_rank'] = d.groupby('session_id').cumcount() + 1
    return d.reset_index(drop=True)


def build(lai_csv: Path, release_root: Path, gap_minutes: float = GAP_MINUTES) -> tuple[pd.DataFrame, dict]:
    log = load(lai_csv)
    release = s.split((release_root / 'queries.txt').read_text(encoding='utf-8', errors='replace'))
    index, ids, counts = match_release(log, release)
    log['release_index'] = index
    owner = log.owner.str.lower()
    log['user'] = owner.map(lambda a: ids.get(a, pseudonym(a)))
    in_release = int(owner[owner.isin(ids)].nunique())
    log['statement'] = log.statement.map(lambda q: rename(q, ids))
    d = sessionize(log, gap_minutes)
    sizes = d.groupby('session_id').size()
    meta = dict(source=lai_csv.name, statements=len(d), users=int(d.user.nunique()),
                users_in_release=in_release,
                first=str(d.time_start.min()), last=str(d.time_start.max()),
                gap_minutes=gap_minutes, sessions=len(sizes),
                sessions_ge3=int((sizes >= 3).sum()), length_median=float(sizes.median()),
                length_max=int(sizes.max()), **counts)
    cols = ['session_id', 'local_rank', 'user', 'time_start', 'time_end', 'gap_s', 'lai_id',
            'release_index', 'statement']
    return d[cols], meta


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--log', type=Path, default=Path('data/sqlshare/lai2023/QueriesWithSession_parsed_v2.csv'))
    ap.add_argument('--release', type=Path, default=Path('data/sqlshare/sqlshare_data_release1'))
    ap.add_argument('--gap-minutes', type=float, default=GAP_MINUTES)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    if args.output.exists():
        print(f'{args.output} exists; output directories are never overwritten', file=sys.stderr)
        return 1
    d, meta = build(args.log, args.release, args.gap_minutes)
    args.output.mkdir(parents=True)
    d.to_parquet(args.output / 'statements.parquet', index=False)
    (args.output / 'summary.json').write_text(json.dumps(meta, indent=1) + '\n')
    print(json.dumps(meta, indent=1))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
