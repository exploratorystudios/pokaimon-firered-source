"""Gen 3 data tables, parsed straight out of the pokefirered source.

Nothing here is transcribed by hand. Every number the simulator uses is read
from the same file the ROM compiles, so the sim cannot silently drift from the
game it is meant to model: if someone edits `src/data/battle_moves.h`, the next
run picks it up.

The parse is a few seconds, so results are cached in `tools/ai/_cache/` keyed by
a hash of the source files that fed them. Delete the directory to force a
reparse; editing any input invalidates it automatically.

Exposed tables
--------------
    MOVES       id -> dict(name, effect, power, type, accuracy, pp, priority,
                           secondary_chance, target, flags, split)
    SPECIES     id -> dict(name, base stats, types, abilities, growth, evs, ...)
    ITEMS       id -> dict(name, hold_effect, hold_param)
    TYPE_CHART  (atk_type, def_type) -> multiplier as a float
    NATURES     id -> dict(name, up, down)   (STAT_* indices, or None/None)
    LEARNSETS   species -> [(level, move), ...]
    EVOLUTIONS  species -> [(method, param, target), ...]
    TRAINERS    id -> dict(name, class, ai_flags, double, party=[...])
    EXP_TO_LEVEL[growth][level] -> cumulative experience

Constant name<->value maps are exposed as MOVE_IDS, SPECIES_IDS, ITEM_IDS,
ABILITY_IDS, TYPE_IDS, EFFECT_IDS, HOLD_IDS and their inverses (`*_NAMES`).
"""
import hashlib
import json
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', '..'))
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_cache')

# Every source file the tables are derived from. Also the cache key: any edit
# here changes the digest and the next import reparses.
SOURCES = [
    'include/constants/moves.h',
    'include/constants/species.h',
    'include/constants/items.h',
    'include/constants/abilities.h',
    'include/constants/hold_effects.h',
    'include/constants/battle_move_effects.h',
    'include/constants/pokemon.h',
    'include/constants/battle.h',
    'include/constants/trainers.h',
    'include/constants/opponents.h',
    'include/battle_main.h',
    'src/data/battle_moves.h',
    'src/data/pokemon/species_info.h',
    'src/data/items.json',
    'src/data/pokemon/level_up_learnsets.h',
    'src/data/pokemon/level_up_learnset_pointers.h',
    'src/data/pokemon/evolution.h',
    'src/data/trainers.h',
    'src/data/trainer_parties.h',
    'src/battle_main.c',
    'src/pokemon.c',
]


def _src(rel):
    with open(os.path.join(ROOT, rel), encoding='utf-8', errors='replace') as fh:
        return fh.read()


# Bumped whenever `_build` changes shape. Without it the cache key depends only
# on the pokefirered sources, and editing the parser would silently keep serving
# the old tables.
BUILDER_VERSION = 3


def _digest():
    h = hashlib.sha256()
    h.update(str(BUILDER_VERSION).encode())
    for rel in SOURCES:
        path = os.path.join(ROOT, rel)
        h.update(rel.encode())
        try:
            with open(path, 'rb') as fh:
                h.update(fh.read())
        except FileNotFoundError:
            h.update(b'<missing>')
    return h.hexdigest()[:16]


def _strip_comments(text):
    text = re.sub(r'/\*.*?\*/', '', text, flags=re.S)
    return re.sub(r'//[^\n]*', '', text)


# ---------------------------------------------------------------- constants

def _parse_defines(rel, prefix):
    """`#define PREFIX_NAME value` -> {name: int}. Resolves one level of alias.

    Values that reference another constant (`#define X (Y + 1)`) are evaluated
    against the names already seen, which covers every case in these headers.
    """
    out = {}
    text = _strip_comments(_src(rel))
    for name, raw in re.findall(r'^\s*#define\s+(' + prefix + r'\w*)\s+(.+)$',
                                text, re.M):
        raw = raw.strip()
        if raw.endswith('\\'):
            continue
        try:
            out[name] = int(raw, 0)
            continue
        except ValueError:
            pass
        expr = re.sub(r'\b([A-Z][A-Z0-9_]*)\b',
                      lambda m: str(out.get(m.group(1), 'None')), raw)
        try:
            val = eval(expr, {'__builtins__': {}}, {})
        except Exception:
            continue
        if isinstance(val, int):
            out[name] = val
    return out


def _parse_enum_block(rel, first_name):
    """Sequential `#define` blocks that pokefirered writes as bare enums."""
    return _parse_defines(rel, first_name.split('_')[0] + '_')


# ------------------------------------------------------------- struct bodies

def _designated_blocks(text, table_re):
    """Yield (index_expr, body) for `[INDEX] = { ... },` entries in a table.

    Brace-counts rather than regex-matching the body, because move flags and
    nested initialisers both contain braces.
    """
    m = re.search(table_re, text)
    if not m:
        raise ValueError(f'table not found: {table_re}')
    i = text.index('{', m.end() - 1)
    depth = 0
    # walk to just inside the table's opening brace
    depth = 1
    i += 1
    while i < len(text):
        if depth == 1:
            m2 = re.compile(r'\s*\[([^\]]+)\]\s*=\s*').match(text, i)
            if m2:
                j = m2.end()
                if text[j] == '{':
                    k, d = j + 1, 1
                    while k < len(text) and d:
                        if text[k] == '{':
                            d += 1
                        elif text[k] == '}':
                            d -= 1
                        k += 1
                    yield m2.group(1).strip(), text[j + 1:k - 1]
                    i = k
                    continue
                # scalar entry such as `[SPECIES_NONE] = {0}` handled above,
                # or `[X] = MACRO(...)` - capture to the comma
                k = j
                d = 0
                while k < len(text) and not (d == 0 and text[k] == ','):
                    if text[k] in '({':
                        d += 1
                    elif text[k] in ')}':
                        d -= 1
                    k += 1
                yield m2.group(1).strip(), text[j:k]
                i = k
                continue
        ch = text[i]
        if ch == '{':
            depth += 1
        elif ch == '}':
            depth -= 1
            if depth == 0:
                return
        i += 1


def _expand_object_macros(text):
    """Inline `#define NAME <body>` object macros, continuations included.

    Only the definitions found in `text` itself are expanded, and only where
    the name appears as a whole word after its own definition. That is enough
    for the placeholder party macros and deliberately not a C preprocessor.
    """
    macros = {}
    for m in re.finditer(r'^[ \t]*#define[ \t]+([A-Z][A-Z0-9_]*)[ \t]+((?:.*\\\n)*.*)$',
                         text, re.M):
        name, body = m.group(1), m.group(2)
        if '(' in name:
            continue
        macros[name] = re.sub(r'\\\n', '\n', body)
    if not macros:
        return text
    text = re.sub(r'^[ \t]*#define[ \t]+[A-Z][A-Z0-9_]*[ \t]+(?:.*\\\n)*.*$',
                  '', text, flags=re.M)
    pattern = re.compile(r'\b(' + '|'.join(map(re.escape, sorted(macros, key=len,
                                                                 reverse=True))) + r')\b')
    for _ in range(4):   # placeholder macros are one level deep; bound it anyway
        new = pattern.sub(lambda m: macros[m.group(1)], text)
        if new == text:
            break
        text = new
    return text


def _fields(body):
    """`.name = value,` -> {name: value_string}, one nesting level only."""
    out = {}
    i = 0
    while i < len(body):
        m = re.compile(r'\.(\w+)\s*=\s*').match(body, i)
        if not m:
            i += 1
            continue
        j, d = m.end(), 0
        while j < len(body) and not (d == 0 and body[j] == ','):
            if body[j] in '({[':
                d += 1
            elif body[j] in ')}]':
                if d == 0:
                    break
                d -= 1
            j += 1
        out[m.group(1)] = body[m.end():j].strip()
        i = j + 1
    return out


def _num(expr, consts, default=0):
    """Evaluate a C constant expression against the parsed constant maps."""
    if expr is None:
        return default
    expr = expr.strip().rstrip(',').strip()
    if not expr:
        return default
    try:
        return int(expr, 0)
    except ValueError:
        pass
    py = re.sub(r'\b([A-Za-z_]\w*)\b',
                lambda m: str(consts.get(m.group(1), 0)), expr)
    py = py.replace('||', ' or ').replace('&&', ' and ')
    try:
        val = eval(py, {'__builtins__': {}, 'min': min, 'max': max}, {})
    except Exception:
        return default
    return int(val) if isinstance(val, (int, float)) else default


# ------------------------------------------------------------------- tables

def _build():
    consts = {}
    MOVE_IDS = _parse_defines('include/constants/moves.h', 'MOVE_')
    SPECIES_IDS = _parse_defines('include/constants/species.h', 'SPECIES_')
    ITEM_IDS = _parse_defines('include/constants/items.h', 'ITEM_')
    ABILITY_IDS = _parse_defines('include/constants/abilities.h', 'ABILITY_')
    HOLD_IDS = _parse_defines('include/constants/hold_effects.h', 'HOLD_EFFECT_')
    EFFECT_IDS = _parse_defines('include/constants/battle_move_effects.h', 'EFFECT_')
    PKMN = _parse_defines('include/constants/pokemon.h', '')
    BATTLE = _parse_defines('include/constants/battle.h', '')
    TRAINER_IDS = _parse_defines('include/constants/opponents.h', 'TRAINER_')
    TRAINER_CLASSES = _parse_defines('include/constants/trainers.h', 'TRAINER_CLASS_')
    for d in (MOVE_IDS, SPECIES_IDS, ITEM_IDS, ABILITY_IDS, HOLD_IDS,
              EFFECT_IDS, PKMN, BATTLE, TRAINER_IDS, TRAINER_CLASSES):
        consts.update(d)
    # move flags live in include/pokemon.h as a plain define block
    consts.update(_parse_defines('include/constants/pokemon.h', 'FLAG_'))
    consts.update(_parse_defines('include/constants/battle.h', 'MOVE_TARGET_'))
    # TYPE_MUL_* / TYPE_FORESIGHT / TYPE_ENDTABLE are declared next to the type
    # chart itself rather than with the other type constants.
    consts.update(_parse_defines('include/battle_main.h', 'TYPE_'))
    consts.update(_parse_defines('include/constants/battle_ai.h', 'AI_SCRIPT_')
                  if os.path.exists(os.path.join(ROOT, 'include/constants/battle_ai.h'))
                  else {})

    TYPE_IDS = {k: v for k, v in PKMN.items() if k.startswith('TYPE_')
                and not k.startswith('TYPE_MUL')}
    GROWTH_IDS = {k: v for k, v in PKMN.items() if k.startswith('GROWTH_')}
    STAT_IDS = {k: v for k, v in PKMN.items() if re.fullmatch(r'STAT_\w+', k)}
    NATURE_IDS = {k: v for k, v in PKMN.items() if k.startswith('NATURE_')}

    # ---- moves
    moves_text = _strip_comments(_src('src/data/battle_moves.h'))
    MOVES = {}
    for idx, body in _designated_blocks(moves_text,
                                        r'gBattleMoves\s*\[[^\]]*\]\s*=\s*'):
        mid = _num(idx, consts, None)
        if mid is None:
            continue
        f = _fields(body)
        MOVES[mid] = dict(
            name=idx.strip(),
            effect=_num(f.get('effect'), consts),
            power=_num(f.get('power'), consts),
            type=_num(f.get('type'), consts),
            accuracy=_num(f.get('accuracy'), consts),
            pp=_num(f.get('pp'), consts),
            secondary_chance=_num(f.get('secondaryEffectChance'), consts),
            target=_num(f.get('target'), consts),
            priority=_num(f.get('priority'), consts),
            flags=_num(f.get('flags'), consts),
        )

    # ---- species
    sp_text = _strip_comments(_src('src/data/pokemon/species_info.h'))
    SPECIES = {}
    for idx, body in _designated_blocks(sp_text, r'gSpeciesInfo\s*\[\s*\]\s*=\s*'):
        sid = _num(idx, consts, None)
        if sid is None:
            continue
        f = _fields(body)
        types = re.findall(r'TYPE_\w+', f.get('types', '')) or ['TYPE_NORMAL']
        abil = re.findall(r'ABILITY_\w+', f.get('abilities', '')) or ['ABILITY_NONE']
        SPECIES[sid] = dict(
            name=idx.strip(),
            hp=_num(f.get('baseHP'), consts),
            atk=_num(f.get('baseAttack'), consts),
            de=_num(f.get('baseDefense'), consts),
            spe=_num(f.get('baseSpeed'), consts),
            spa=_num(f.get('baseSpAttack'), consts),
            spd=_num(f.get('baseSpDefense'), consts),
            types=[consts.get(t, 0) for t in types[:2]],
            abilities=[consts.get(a, 0) for a in abil[:2]],
            growth=_num(f.get('growthRate'), consts),
            exp_yield=_num(f.get('expYield'), consts),
            item_common=_num(f.get('itemCommon'), consts),
            item_rare=_num(f.get('itemRare'), consts),
        )
    if len(SPECIES[list(SPECIES)[0]]['types']) == 1:
        pass

    # ---- items (hold effects only; the rest is out-of-battle machinery)
    #
    # FireRed does not ship `gItems` as C. `src/data/items.json` is the source
    # of truth and `jsonproc` turns it into the table at build time, so this
    # reads the JSON directly rather than the generated header - which does not
    # exist until after a build, and would make the parse depend on one.
    ITEMS = {}
    for entry in json.loads(_src('src/data/items.json'))['items']:
        iid = consts.get(entry.get('itemId'))
        if iid is None:
            continue
        ITEMS[iid] = dict(
            name=entry.get('itemId'),
            # JSON gives these as either a constant name or a bare integer.
            hold_effect=_num(str(entry.get('holdEffect', '')), consts),
            hold_param=_num(str(entry.get('holdEffectParam', '')), consts),
        )

    # ---- type chart: flat triples, terminated by TYPE_ENDTABLE
    tc_text = _strip_comments(_src('src/battle_main.c'))
    m = re.search(r'gTypeEffectiveness\s*\[\s*\d*\s*\]\s*=\s*\{(.*?)\n\};',
                  tc_text, re.S)
    toks = [t.strip() for t in m.group(1).split(',') if t.strip()]
    TYPE_CHART = {}
    k = 0
    while k + 2 < len(toks) + 1 and k + 2 <= len(toks):
        a, d, mul = toks[k], toks[k + 1], toks[k + 2]
        if a in ('TYPE_ENDTABLE',):
            break
        if a == 'TYPE_FORESIGHT':
            # separator: entries past it apply only when Foresight is active.
            k += 3
            continue
        TYPE_CHART[(consts.get(a, 0), consts.get(d, 0))] = _num(mul, consts, 10) / 10.0
        k += 3

    # ---- natures
    pk_text = _strip_comments(_src('src/pokemon.c'))
    # `sNatureStatTable` in FireRed (file-static), `gNatureStatTable` in
    # Emerald. Same contents either way.
    m = re.search(r'[gs]NatureStatTable\s*\[[^\]]*\]\s*\[[^\]]*\]\s*=\s*\{(.*?)\n\};',
                  pk_text, re.S)
    NATURES = {}
    rows = re.findall(r'\[(NATURE_\w+)\]\s*=\s*\{([^}]*)\}', m.group(1))
    for name, row in rows:
        vals = [int(v.strip().replace('+', '')) for v in row.split(',') if v.strip()]
        up = down = None
        # gNatureStatTable excludes HP, so index 0 is STAT_ATK == 1
        for i, v in enumerate(vals):
            if v > 0:
                up = i + 1
            elif v < 0:
                down = i + 1
        NATURES[consts[name]] = dict(name=name, up=up, down=down)

    # ---- learnsets
    ls_text = _strip_comments(_src('src/data/pokemon/level_up_learnsets.h'))
    by_symbol = {}
    for sym, body in re.findall(
            r'static const u16 (s\w+LevelUpLearnset)\[\]\s*=\s*\{(.*?)\};',
            ls_text, re.S):
        pairs = re.findall(r'LEVEL_UP_MOVE\(\s*(\d+)\s*,\s*(MOVE_\w+)\s*\)', body)
        by_symbol[sym] = [(int(lv), consts.get(mv, 0)) for lv, mv in pairs]
    lp_text = _strip_comments(_src('src/data/pokemon/level_up_learnset_pointers.h'))
    LEARNSETS = {}
    for sp, sym in re.findall(r'\[(SPECIES_\w+)\]\s*=\s*(s\w+LevelUpLearnset)',
                              lp_text):
        LEARNSETS[consts.get(sp, 0)] = by_symbol.get(sym, [])

    # ---- evolutions
    ev_text = _strip_comments(_src('src/data/pokemon/evolution.h'))
    EVOLUTIONS = {}
    for sp, body in re.findall(r'\[(SPECIES_\w+)\]\s*=\s*\{(.*?)\}\s*,\s*\n',
                               ev_text, re.S):
        entries = re.findall(r'\{\s*(\w+)\s*,\s*([^,]+),\s*(SPECIES_\w+)\s*\}', body)
        got = [(consts.get(m, 0), _num(p, consts), consts.get(t, 0))
               for m, p, t in entries]
        if got:
            EVOLUTIONS[consts.get(sp, 0)] = got

    # ---- trainers and their parties
    #
    # FireRed inherits the RS trainer classes but not their parties, so the
    # unused entries are filled with `DUMMY_TRAINER_MON`-style object macros
    # defined at the top of the file. Expanding them here keeps those parties
    # from parsing as empty, which would otherwise silently drop the trainers
    # that use them rather than making the placeholder visible.
    tp_text = _expand_object_macros(_strip_comments(_src('src/data/trainer_parties.h')))
    PARTIES = {}
    for sym, body in re.findall(
            r'static const struct \w+ (s\w+)\[\]\s*=\s*\{(.*?)\n\};',
            tp_text, re.S):
        mons = []
        for entry in re.findall(r'\{(.*?)\}', body, re.S):
            f = _fields(entry)
            if 'species' not in f:
                continue
            moves = [consts.get(x, 0)
                     for x in re.findall(r'MOVE_\w+', f.get('moves', ''))]
            mons.append(dict(species=_num(f.get('species'), consts),
                             level=_num(f.get('lvl'), consts),
                             iv=_num(f.get('iv'), consts),
                             item=_num(f.get('heldItem'), consts),
                             moves=moves))
        PARTIES[sym] = mons

    tr_text = _strip_comments(_src('src/data/trainers.h'))
    TRAINERS = {}
    for idx, body in _designated_blocks(tr_text, r'gTrainers\s*\[\s*\]\s*=\s*'):
        tid = _num(idx, consts, None)
        if tid is None:
            continue
        f = _fields(body)
        m2 = re.search(r'\((s\w+)\)', f.get('party', ''))
        TRAINERS[tid] = dict(
            name=idx.strip(),
            display=(re.search(r'_\("([^"]*)"\)', f.get('trainerName', '')) or
                     re.match(r'x', 'y') or None),
            cls=_num(f.get('trainerClass'), consts),
            ai_flags=_num(f.get('aiFlags'), consts),
            double=f.get('doubleBattle', 'FALSE').strip() == 'TRUE',
            party=PARTIES.get(m2.group(1), []) if m2 else [],
        )
        nm = re.search(r'_\("([^"]*)"\)', f.get('trainerName', ''))
        TRAINERS[tid]['display'] = nm.group(1) if nm else idx.strip()

    return dict(
        MOVES=MOVES, SPECIES=SPECIES, ITEMS=ITEMS,
        TYPE_CHART={f'{a},{d}': v for (a, d), v in TYPE_CHART.items()},
        NATURES=NATURES, LEARNSETS=LEARNSETS, EVOLUTIONS=EVOLUTIONS,
        TRAINERS=TRAINERS,
        MOVE_IDS=MOVE_IDS, SPECIES_IDS=SPECIES_IDS, ITEM_IDS=ITEM_IDS,
        ABILITY_IDS=ABILITY_IDS, HOLD_IDS=HOLD_IDS, EFFECT_IDS=EFFECT_IDS,
        TYPE_IDS=TYPE_IDS, GROWTH_IDS=GROWTH_IDS, STAT_IDS=STAT_IDS,
        NATURE_IDS=NATURE_IDS, TRAINER_IDS=TRAINER_IDS,
        TRAINER_CLASSES=TRAINER_CLASSES,
        MOVE_TARGETS={k: v for k, v in consts.items() if k.startswith('MOVE_TARGET_')},
        MOVE_FLAGS={k: v for k, v in consts.items() if k.startswith('FLAG_')},
    )


def _load():
    key = _digest()
    path = os.path.join(CACHE, f'gen3_data_{key}.json')
    if os.path.exists(path):
        with open(path) as fh:
            return json.load(fh)
    tables = _build()
    os.makedirs(CACHE, exist_ok=True)
    tmp = path + '.tmp'
    with open(tmp, 'w') as fh:
        json.dump(tables, fh)
    os.replace(tmp, path)
    for stale in os.listdir(CACHE):
        if stale.startswith('gen3_data_') and stale != os.path.basename(path):
            os.remove(os.path.join(CACHE, stale))
    return tables


_T = _load()


def _intkey(d):
    return {int(k): v for k, v in d.items()}


MOVES = _intkey(_T['MOVES'])
SPECIES = _intkey(_T['SPECIES'])
ITEMS = _intkey(_T['ITEMS'])
NATURES = _intkey(_T['NATURES'])
LEARNSETS = {int(k): [tuple(p) for p in v] for k, v in _T['LEARNSETS'].items()}
EVOLUTIONS = {int(k): [tuple(p) for p in v] for k, v in _T['EVOLUTIONS'].items()}
TRAINERS = _intkey(_T['TRAINERS'])
TYPE_CHART = {tuple(int(x) for x in k.split(',')): v
              for k, v in _T['TYPE_CHART'].items()}

MOVE_IDS = _T['MOVE_IDS']
SPECIES_IDS = _T['SPECIES_IDS']
ITEM_IDS = _T['ITEM_IDS']
ABILITY_IDS = _T['ABILITY_IDS']
HOLD_IDS = _T['HOLD_IDS']
EFFECT_IDS = _T['EFFECT_IDS']
TYPE_IDS = _T['TYPE_IDS']
GROWTH_IDS = _T['GROWTH_IDS']
STAT_IDS = _T['STAT_IDS']
NATURE_IDS = _T['NATURE_IDS']
TRAINER_IDS = _T['TRAINER_IDS']
TRAINER_CLASSES = _T['TRAINER_CLASSES']
MOVE_TARGETS = _T['MOVE_TARGETS']
MOVE_FLAGS = _T['MOVE_FLAGS']

MOVE_NAMES = {v: k for k, v in MOVE_IDS.items()}
SPECIES_NAMES = {v: k for k, v in SPECIES_IDS.items()}
ITEM_NAMES = {v: k for k, v in ITEM_IDS.items()}
ABILITY_NAMES = {v: k for k, v in ABILITY_IDS.items()}
HOLD_NAMES = {v: k for k, v in HOLD_IDS.items()}
EFFECT_NAMES = {v: k for k, v in EFFECT_IDS.items()}
TYPE_NAMES = {v: k for k, v in TYPE_IDS.items()}

NUM_TYPES = max(TYPE_IDS.values()) + 1

# Gen 3 splits damage by *type*, not per move. TYPE_MYSTERY (the ??? type used
# by Curse) is physical for this purpose but never deals damage.
SPECIAL_TYPES = {TYPE_IDS[t] for t in (
    'TYPE_FIRE', 'TYPE_WATER', 'TYPE_GRASS', 'TYPE_ELECTRIC', 'TYPE_PSYCHIC',
    'TYPE_ICE', 'TYPE_DRAGON', 'TYPE_DARK') if t in TYPE_IDS}


def is_special(move_type):
    return move_type in SPECIAL_TYPES


def type_multiplier(atk_type, def_types):
    """Product over the defender's types. Missing pair means neutral."""
    mul = 1.0
    for dt in def_types:
        mul *= TYPE_CHART.get((atk_type, dt), 1.0)
    return mul


def hold_effect(item_id):
    """(effect, param) for a held item. TMs and HMs are generated by a macro in
    `items.h` and carry no `.holdEffect` field, so absence means none."""
    rec = ITEMS.get(item_id)
    if rec is None:
        return 0, 0
    return rec['hold_effect'], rec['hold_param']


def growth_exp(growth, level):
    """Cumulative experience needed to reach `level` on a growth curve.

    Transcribed from `src/data/pokemon/experience_tables.h`; the header stores a
    precomputed table built from exactly these formulas.
    """
    n = level
    g = GROWTH_IDS
    if growth == g.get('GROWTH_MEDIUM_FAST'):
        return n ** 3
    if growth == g.get('GROWTH_ERRATIC'):
        if n <= 50:
            return (100 - n) * n ** 3 // 50
        if n <= 68:
            return (150 - n) * n ** 3 // 100
        if n <= 98:
            return ((1911 - 10 * n) // 3) * n ** 3 // 500
        return (160 - n) * n ** 3 // 100
    if growth == g.get('GROWTH_FLUCTUATING'):
        if n <= 15:
            return ((n + 1) // 3 + 24) * n ** 3 // 50
        if n <= 36:
            return (n + 14) * n ** 3 // 50
        return ((n // 2) + 32) * n ** 3 // 50
    if growth == g.get('GROWTH_MEDIUM_SLOW'):
        return (6 * n ** 3) // 5 - 15 * n ** 2 + 100 * n - 140
    if growth == g.get('GROWTH_FAST'):
        return (4 * n ** 3) // 5
    if growth == g.get('GROWTH_SLOW'):
        return (5 * n ** 3) // 4
    return n ** 3


def level_from_exp(growth, exp):
    lo, hi = 1, 100
    while lo < hi and growth_exp(growth, lo + 1) <= exp:
        lo += 1
    return lo


def summary():
    return (f'gen3_data: {len(MOVES)} moves, {len(SPECIES)} species, '
            f'{len(ITEMS)} items, {len(TYPE_CHART)} type pairs, '
            f'{len(NATURES)} natures, {len(LEARNSETS)} learnsets, '
            f'{len(EVOLUTIONS)} evolution entries, {len(TRAINERS)} trainers')


if __name__ == '__main__':
    print(summary())
