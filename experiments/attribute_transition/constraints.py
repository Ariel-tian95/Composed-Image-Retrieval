"""Independent rule parser inspired by SoFT's bidirectional constraints.

No SoFT source copied. Native labels come from memberb/vocabulary.json
(dbb2e55). Unknown, comparative and conflicting requests abstain.
"""
import re
import json
from pathlib import Path

ATTRS = ('category', 'color', 'sleeve_length', 'neckline', 'pattern', 'material_texture')
ALIASES = {
    'Long Sleeved': ['long sleeve', 'long sleeves', 'long sleeved', '长袖'],
    'Short Sleeves': ['short sleeve', 'short sleeves', 'short sleeved', '短袖'],
    'Sleeveless': ['sleeveless', '无袖'], 'Stripes': ['striped', 'stripes', '条纹'],
    'Floral': ['floral', 'flower print', '花卉', '碎花'], 'Checkered': ['checkered', 'checked'],
    'Plaid': ['plaid', '格纹'], 'Polka Dot': ['polka dot', 'polka dots', '波点'],
    'V-Necks': ['v neck', 'v neckline', 'v领'], 'Round Neck': ['round neck', 'crew neck', '圆领'],
    'Collared': ['collared', 'collar', '翻领'], 'Turtlenecks': ['turtleneck', '高领'],
    'Gray': ['gray', 'grey', '灰色'], 'Maroon': ['maroon', 'burgundy'],
    'Red': ['red', '红色'], 'Blue': ['blue', '蓝色'], 'White': ['white', '白色'],
    'Black': ['black', '黑色'], 'Green': ['green', '绿色'], 'Yellow': ['yellow', '黄色'],
    'Knit': ['knit', 'knitted', '针织'], 'Cotton': ['cotton', '棉'],
    'Lace': ['lace', '蕾丝'], 'Denim': ['denim', '牛仔'],
}
FIELDS = {'category': r'category|garment type|服装类别', 'color': r'colou?r|颜色',
          'sleeve_length': r'sleeves?|袖长', 'neckline': r'neckline|领口',
          'pattern': r'pattern|print|图案', 'material_texture': r'material|texture|fabric|材质|纹理'}


def normalize(text):
    return re.sub(r'[-_]', ' ', text.lower()).replace("doesn't", 'does not')


def phrase(pattern):
    return (r'(?<![a-z])' + re.escape(normalize(pattern)) + r'(?![a-z])')


def parse(text, vocabulary):
    text = normalize(text)
    found = []
    # Clauses delimit operation scope. A from-X-to-Y transition marks X as
    # explicitly removed, including multi-label attributes (no inferred absence).
    text = re.sub(r'\bfrom\s+(.+?)\s+to\s+', r'remove \1; modify ', text)
    text = re.sub(r'从(.+?)改[为成]', r'去掉\1; 改成', text)
    clauses = re.split(r'[;,.，。；]|\band\b|\bbut\b|\binstead\b|同时|并且|(?=\b(?:keep|retain|preserve|remove|exclude|add)\b)|(?=保留|保持|去掉|排除|添加)', text)
    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue
        op = 'modify'
        if re.search(r'\b(no|not|without|remove|exclude|avoid)\b|去掉|排除|不要', clause):
            op = 'remove'
        elif re.search(r'\b(keep|retain|preserve|same)\b|保留|保持', clause):
            op = 'keep'
        elif re.search(r'\b(add|include)\b|添加|增加', clause):
            op = 'add'
        comparative = bool(re.search(r'\b(more|less|longer|shorter|lighter|darker|similar|different)\b|更|较', clause))
        matched = set()
        spans = []
        for attr in ATTRS:
            for label in vocabulary[attr]['classes']:
                for alias in ALIASES.get(label, [label]):
                    for m in re.finditer(phrase(alias), clause):
                        spans.append((m.start(), m.end(), attr, label))
        # Prefer longest phrase: Pin Stripes must not also imply Stripes.
        selected = []
        for span in sorted(set(spans), key=lambda s: -(s[1]-s[0])):
            if not any(span[0] < s[1] and s[0] < span[1] for s in selected):
                selected.append(span)
        for _, _, attr, label in selected:
            matched.add(attr)
            found.append(dict(attribute=attr, operation=op, value=label,
                              status='unknown' if comparative else 'parsed',
                              reason='relative/ambiguous wording' if comparative else 'explicit native value', text=clause))
        for attr, field in FIELDS.items():
            if attr not in matched and re.search(field, clause):
                found.append(dict(attribute=attr, operation=op, value=None,
                    status='parsed' if op == 'keep' and not comparative else 'unknown',
                    reason='reference value requested' if op == 'keep' else 'unsupported or relative value', text=clause))
        if not selected and not any(re.search(f, clause) for f in FIELDS.values()):
            found.append(dict(attribute=None, operation='unknown', value=None, status='unknown',
                              reason='unrecognized clause', text=clause))
    # Single-valued attributes cannot satisfy two positive targets. Unsupported
    # requests in an attribute also prevent a partial confident interpretation.
    for attr in ATTRS:
        items = [r for r in found if r['attribute'] == attr]
        positive = {r['value'] for r in items if r['operation'] != 'remove' and r['value']}
        negative = {r['value'] for r in items if r['operation'] == 'remove'}
        conflict = bool(positive & negative) or (vocabulary[attr]['type'] == 'single' and len(positive) > 1)
        uncertain = any(r['status'] == 'unknown' for r in items)
        if conflict or uncertain:
            for r in items:
                r.update(status='conflict' if conflict else 'unknown', reason='conflicting values' if conflict else 'incomplete attribute interpretation')
        if not items:
            found.append(dict(attribute=attr, operation='unspecified', value=None, status='unspecified', reason='no explicit request', text=''))
    return list({json.dumps(r, sort_keys=True): r for r in found}.values())


def load_vocabulary(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))['attributes']
