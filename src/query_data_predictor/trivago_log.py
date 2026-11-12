"""trivago RecSys Challenge 2019 hotel-search sessions as filter sessions over a city's hotels.

The log (`train.csv`) has one row per action with the filters active at that
action (`current_filters`, pipe-separated), and `item_metadata.csv` lists each
hotel's properties. A session searches one city; the table for a city is every
hotel shown in an impression list for that city (train and test), with
columns built from the properties:

- `stars` (1-5) and `rating` (1 satisfactory, 2 good, 3 very good, 4 excellent;
  the rating properties are nested, so an item's level is its highest);
- `type_<group>` (0/1) for the accommodation types, grouped as trivago's
  buttons group them (Hotel, Motel, Resort and Hostal are one button);
- `price`, the item's median displayed price;
- one 0/1 column for each of the most often filtered amenities.

A filter state becomes a conjunction: star buttons select a set of classes,
read as `stars ge <lowest>`; rating buttons as `rating ge <lowest>`; one type
group as `type_<group> eq 1`; an amenity as `<amenity> eq 1`. Sort orders
("Sort by Price", "Focus on Distance", "Best Value") are not predicates and are
ignored, as are filters with no property behind them (deals, "Breakfast
Included", "Hotel Chain"). A star set that is not a run up to 5, or types from
more than one group, can only be approximated and is counted.

Sessions are the log's sessions, cut where the city changes. As for SQLShare,
consecutive rows with the same mapped state are one state, and the destination
is the last filtered display (react_ida_gonogo.label). The click-out at the end
of the session is a check on the mapping: the clicked hotel should satisfy the
final state.

Users are split by a fixed hash of `user_id`: buckets 0-1 of 10 are dev, the
rest are held out for the pre-registered run.

The licence of the Kaggle mirror is unknown; use this for internal feasibility
until trivago confirms terms.

    python -m query_data_predictor.trivago_log --data data/trivago2019/raw --feasibility
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd

from . import react_ida_gonogo as g
from .sqlshare import MAX_COLUMNS, TableProject

logger = logging.getLogger(__name__)

STARS = {f'{i} Star': i for i in range(1, 6)}
RATING = {'Satisfactory Rating': 1, 'Good Rating': 2, 'Very Good Rating': 3, 'Excellent Rating': 4}
TYPES = {
    'Hotel': 'hotel', 'Motel': 'hotel', 'Resort': 'hotel', 'Hostal (ES)': 'hotel',
    'House / Apartment': 'apartment', 'Serviced Apartment': 'apartment',
    'Bed & Breakfast': 'guesthouse', 'Guest House': 'guesthouse', 'Pousada (BR)': 'guesthouse',
    'Casa Rural (ES)': 'guesthouse', 'Farmstay': 'guesthouse',
    'Hostel': 'hostel', 'Camping Site': 'camping',
}
GROUPS = ['hotel', 'apartment', 'guesthouse', 'hostel', 'camping']
FIXED = ['stars', 'rating', 'price'] + [f'type_{t}' for t in GROUPS]
N_AMENITIES = MAX_COLUMNS - len(FIXED)
DEV_BUCKETS = 2  # of 10


def split(user_id: str) -> str:
    return 'dev' if int(hashlib.sha256(user_id.encode()).hexdigest()[:8], 16) % 10 < DEV_BUCKETS else 'heldout'


def column(prop: str) -> str:
    return prop.lower().strip()


def is_sort(name: str) -> bool:
    return name.startswith(('Sort ', 'Focus on ')) or name == 'Best Value'


def amenities(filter_counts: Counter, properties: set[str]) -> list[str]:
    """The most often filtered properties that are not stars, ratings or types."""
    out = [f for f, _ in filter_counts.most_common()
           if f in properties and f not in STARS and f not in RATING and f not in TYPES]
    return out[:N_AMENITIES]


def map_filters(text: str | float, kept: set[str]) -> tuple[tuple[g.Atom, ...], Counter]:
    """A `current_filters` value as atoms, with a count of what could not be mapped exactly."""
    notes: Counter = Counter()
    if not isinstance(text, str) or not text:
        return (), notes
    stars, rating, groups, atoms = set(), set(), set(), []
    for f in text.split('|'):
        if f in STARS:
            stars.add(STARS[f])
        elif f in RATING:
            rating.add(RATING[f])
        elif f in TYPES:
            groups.add(TYPES[f])
        elif f in kept:
            atoms.append(g.Atom(column(f), 'eq', '1'))
        elif is_sort(f):
            notes['sort'] += 1
        else:
            notes['unmapped'] += 1
    if stars:
        lo = min(stars)
        if stars != set(range(lo, 6)):
            notes['stars approximated'] += 1
        atoms.append(g.Atom('stars', 'ge', str(lo)))
    if rating:
        atoms.append(g.Atom('rating', 'ge', str(min(rating))))
    if len(groups) == 1:
        atoms.append(g.Atom(f'type_{groups.pop()}', 'eq', '1'))
    elif groups:
        notes['types from several groups'] += 1
    return tuple(sorted(dict.fromkeys(atoms), key=lambda a: (a.field, a.op, a.term))), notes


def item_table(props: pd.Series, prices: pd.Series, kept: list[str]) -> pd.DataFrame:
    """One row per item: `props` maps item id to its pipe-separated properties."""
    sets = props.fillna('').str.split('|').map(set)
    df = pd.DataFrame(index=props.index)
    df['stars'] = sets.map(lambda s: max((v for k, v in STARS.items() if k in s), default=np.nan))
    df['rating'] = sets.map(lambda s: max((v for k, v in RATING.items() if k in s), default=0))
    df['price'] = prices.reindex(props.index)
    for t in GROUPS:
        names = {k for k, v in TYPES.items() if v == t}
        df[f'type_{t}'] = sets.map(lambda s: int(bool(s & names)))
    for a in kept:
        df[column(a)] = sets.map(lambda s: int(a in s))
    return df


# ------------------------------------------------------------------ loading

LOG_COLUMNS = ['user_id', 'session_id', 'timestamp', 'step', 'action_type', 'reference', 'city',
               'current_filters', 'impressions', 'prices']


def read_log(root: Path, which: str = 'train') -> pd.DataFrame:
    return pd.read_csv(root / f'{which}.csv', usecols=LOG_COLUMNS, dtype=str)


def city_items(logs: list[pd.DataFrame]) -> tuple[dict[str, set[str]], pd.Series]:
    """Items shown per city (from impression lists) and each item's median displayed price."""
    items: dict[str, set[str]] = defaultdict(set)
    prices: dict[str, list[float]] = defaultdict(list)
    for log in logs:
        rows = log[log.impressions.notna()]
        for city, imp, pr in zip(rows.city, rows.impressions, rows.prices):
            ids = imp.split('|')
            items[city].update(ids)
            if isinstance(pr, str):
                for i, p in zip(ids, pr.split('|')):
                    prices[i].append(float(p))
    return dict(items), pd.Series({i: float(np.median(v)) for i, v in prices.items()}, dtype=float)


class Segment:
    """One session's actions in one city."""

    def __init__(self, session_id: str, user_id: str, city: str):
        self.session_id, self.user_id, self.city = session_id, user_id, city
        self.states: list[tuple[g.Atom, ...]] = []
        self.clickout: str | None = None
        self.n_rows = 0


def segments(log: pd.DataFrame, kept: set[str], notes: Counter) -> list[Segment]:
    log = log.sort_values(['session_id', 'step'], kind='stable', key=lambda s: s.astype(int) if s.name == 'step' else s)
    out: list[Segment] = []
    for sid, uid, city, action, ref, filters in zip(log.session_id, log.user_id, log.city, log.action_type,
                                                     log.reference, log.current_filters):
        if not out or out[-1].session_id != sid or out[-1].city != city:
            out.append(Segment(sid, uid, city))
        seg = out[-1]
        seg.n_rows += 1
        atoms, n = map_filters(filters, kept)
        notes.update(n)
        if not seg.states or seg.states[-1] != atoms:
            seg.states.append(atoms)
        if action == 'clickout item':
            seg.clickout = ref
    return out


def replay(root: Path, which_split: str = 'dev', min_steps: int = 3, max_sessions: int | None = None
           ) -> tuple[dict[int, TableProject], list[g.Session], dict, dict[int, dict]]:
    """Qualifying sessions of one split as REACT-IDA sessions over per-city hotel tables.

    Returns the projects, the sessions, counts, and per session the city, the
    trivago ids and whether the clicked item satisfies the destination.
    """
    train = read_log(root, 'train')
    test = read_log(root, 'test')
    meta: dict = dict(rows=len(train), sessions_all=int(train.session_id.nunique()),
                      users_all=int(train.user_id.nunique()))
    filter_counts = Counter(f for s in train.current_filters.dropna() for f in s.split('|'))
    meta['filter_mentions'] = sum(filter_counts.values())
    meta['filter_mentions_sort'] = sum(c for f, c in filter_counts.items() if is_sort(f))
    meta_items = pd.read_csv(root / 'item_metadata.csv', dtype=str).set_index('item_id').properties
    properties = {p for s in meta_items.dropna() for p in s.split('|')}
    kept = amenities(filter_counts, properties)
    mapped = set(kept) | set(STARS) | set(RATING) | set(TYPES)
    meta['amenity_columns'] = kept
    meta['filter_mentions_mapped'] = sum(c for f, c in filter_counts.items() if f in mapped)
    meta['predicate_mentions_mapped_share'] = round(
        meta['filter_mentions_mapped'] / (meta['filter_mentions'] - meta['filter_mentions_sort']), 4)
    items, prices = city_items([train, test])

    log = train[train.user_id.map(split) == which_split]
    meta['split'] = which_split
    meta['users_split'] = int(log.user_id.nunique())
    meta['sessions_split'] = int(log.session_id.nunique())
    notes: Counter = Counter()
    segs = segments(log, set(kept), notes)
    meta['mapping_notes'] = dict(notes.most_common())
    meta['segments'] = len(segs)
    drops: Counter = Counter()
    cand = [s for s in segs if len(s.states) >= min_steps]
    drops['fewer than 3 states'] = len(segs) - len(cand)
    cand.sort(key=lambda s: hashlib.sha256(s.session_id.encode()).hexdigest())
    if max_sessions is not None and len(cand) > max_sessions:
        drops['beyond --max-sessions'] = len(cand) - max_sessions
        cand = cand[:max_sessions]

    projects: dict[int, TableProject] = {}
    pid_of: dict[str, int] = {}
    users: dict[str, int] = {}
    out: list[g.Session] = []
    info: dict[int, dict] = {}
    for seg in cand:
        if seg.city not in pid_of:
            ids = sorted(i for i in items.get(seg.city, ()) if i in meta_items.index)
            if len(ids) < 10:
                pid_of[seg.city] = -1
            else:
                df = item_table(meta_items.loc[ids], prices, kept)
                pid = len(projects)
                projects[pid] = TableProject(pid, df.reset_index(drop=True))
                projects[pid].item_ids = ids
                pid_of[seg.city] = pid
        pid = pid_of[seg.city]
        if pid < 0:
            drops['city with fewer than 10 known hotels'] += 1
            continue
        p = projects[pid]
        steps, prev = [], ()
        for atoms in seg.states:
            changed = [a.field for a in atoms if a not in prev] + \
                      [a.field for a in prev if a.field not in {b.field for b in atoms}]
            steps.append(g.Step('filter', changed[0] if changed else None, atoms, (), p.mask(atoms), prev, ()))
            prev = atoms
        sid = len(info)
        uid = users.setdefault(seg.user_id, len(users))
        sess = g.Session(sid, uid, pid, seg.clickout is not None, steps)
        lab = g.label(sess, p.n)
        if lab is None:
            drops['no filtered endpoint'] += 1
            continue
        if lab.arrival < 1:
            drops['endpoint reached at the first state'] += 1
            continue
        clicked = None
        if seg.clickout is not None and seg.clickout in p.item_ids:
            clicked = bool(lab.mask[p.item_ids.index(seg.clickout)])
        info[sid] = dict(session=seg.session_id, user=seg.user_id, city=seg.city, clickout=seg.clickout,
                         clickout_in_destination=clicked)
        out.append(sess)
    meta.update(session_drops=dict(drops.most_common()), n_sessions=len(out), n_users=len({s.user_id for s in out}),
                n_cities=len({s.project_id for s in out}))
    return projects, out, meta, info


def describe(projects: dict[int, TableProject], sess: list[g.Session], meta: dict, info: dict[int, dict]) -> dict:
    lab = {s.session_id: g.label(s, projects[s.project_id].n) for s in sess}
    arrivals = sorted(l.arrival for l in lab.values())
    clicked = [v['clickout_in_destination'] for v in info.values() if v['clickout_in_destination'] is not None]
    sizes = sorted(projects[s.project_id].n for s in sess)
    return dict(
        meta,
        states_median=sorted(len(s.steps) for s in sess)[len(sess) // 2] if sess else None,
        arrival_median=arrivals[len(arrivals) // 2] if arrivals else None,
        arrival_ge2=sum(a >= 2 for a in arrivals),
        destination_filters_median=sorted(len(l.filters) for l in lab.values())[len(lab) // 2] if lab else None,
        destination_support_median=float(np.median([l.mask.mean() for l in lab.values()])) if lab else None,
        city_hotels_median=sizes[len(sizes) // 2] if sizes else None,
        clickout_checked=len(clicked), clickout_in_destination_share=round(float(np.mean(clicked)), 4) if clicked else None,
    )


METHODS = ['random', 'current', 'crowd', 'insight_global', 'insight_context', 'predicate_relax',
           'attention_belief', 'goal_recog', 'goal_recog_crowd', 'goal_recog_prior']
BETA_FOLDS = 10  # beta per user group, fitted on the other nine groups


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', type=Path, default=Path('data/trivago2019/raw'))
    ap.add_argument('--split', choices=['dev', 'heldout'], default='dev')
    ap.add_argument('--prereg', type=Path, help='the frozen pre-registration; required for --split heldout')
    ap.add_argument('--max-sessions', type=int, help='evaluate a fixed hash-ordered sample of this many sessions')
    ap.add_argument('--feasibility', action='store_true', help='build sessions and print the counts only')
    ap.add_argument('--output', type=Path, help='run the evaluation and write it here')
    ap.add_argument('--top-k', type=int, default=g.TOP_K)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    if args.split == 'heldout' and (args.prereg is None or not args.prereg.exists()):
        print('the held-out split runs only against a frozen pre-registration (--prereg FILE)', file=sys.stderr)
        return 1
    if args.output is not None and args.output.exists():
        print(f'{args.output} exists; output directories are never overwritten', file=sys.stderr)
        return 1
    projects, sess, meta, info = replay(args.data, args.split, max_sessions=args.max_sessions)
    summary = describe(projects, sess, meta, info)
    print(json.dumps(summary, indent=1))
    if args.feasibility or args.output is None:
        return 0
    from . import react_ida_recognition as r
    betas = r.prepare(projects, sess, folds=BETA_FOLDS)
    labels, points = g.evaluate(projects, sess, METHODS, args.top_k)
    labels['city'] = labels.session_id.map(lambda i: info[i]['city'])
    labels['clickout_in_destination'] = labels.session_id.map(lambda i: info[i]['clickout_in_destination'])
    table, _ = g.summarise(labels, points, METHODS)
    args.output.mkdir(parents=True)
    labels.to_csv(args.output / 'labels.csv', index=False)
    points.to_csv(args.output / 'points.csv', index=False)
    table.to_csv(args.output / 'summary.csv', index=False)
    (args.output / 'config.json').write_text(json.dumps(dict(
        methods=METHODS, top_k=args.top_k, split=args.split, prereg=str(args.prereg) if args.prereg else None,
        meta=summary, betas_leave_user_out={str(k): v for k, v in betas.items()}), indent=1, default=str))
    sub = table[table.population == 'all']
    show = sub.pivot_table(index='method', columns='slice', values='hitk')
    n = sub.groupby('slice').sessions.max().to_dict()
    show.columns = [f'{c} (n={n[c]})' for c in show.columns]
    lines = [f'# trivago destination recovery ({args.split})', '', f'hit@{args.top_k}, all sessions:', '',
             g._markdown(show), '']
    (args.output / 'summary.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    return 0


if __name__ == '__main__':
    sys.exit(main())
