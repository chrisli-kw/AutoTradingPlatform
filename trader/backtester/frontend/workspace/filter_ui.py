"""Persistent typed condition builder with stable, individually removable rows."""
import hashlib
import json
import uuid

import pandas as pd
import streamlit as st

from filters import apply_filters, field_kind, operators, NULL_OPS
from preferences import load_filter_preferences, save_filter_preferences


def _identity(key):
    return hashlib.sha256((str(st.session_state.get('workspace_path', ''))+'\0'+key).encode()).hexdigest()


def _model(key):
    scope = _identity(key)
    state_key = '_filter_model:'+scope
    if state_key not in st.session_state:
        saved = load_filter_preferences(scope)
        rows = saved.get('rows', [])
        rows = [dict(row) for row in rows[:20] if isinstance(row, dict)] if isinstance(rows, list) else []
        for row in rows:
            row.setdefault('id', uuid.uuid4().hex)
        formula = saved.get('formula', '')
        st.session_state[state_key] = dict(rows=rows, match=saved.get('match', 'AND'), revision=uuid.uuid4().hex,
                                           formula=formula if isinstance(formula, str) else '',
                                           formula_revision=saved.get('formula_revision', ''),
                                           show_rows=saved.get('show_rows', True) is not False,
                                           show_formula=saved.get('show_formula', True) is not False)
    return scope, st.session_state[state_key]


def _save(scope, model):
    try:
        keys = ('rows', 'match', 'formula', 'formula_revision', 'show_rows', 'show_formula')
        save_filter_preferences(scope, {key: model[key] for key in keys if key in model})
    except OSError as error:
        st.error(f'篩選條件仍保留於本次工作階段，但本機保存失敗：{error}')


def seed_filters(key, conditions):
    """Replace a builder from a statistics drill-through without executing code."""
    scope, model = _model(key)
    model.update(rows=[dict(condition, id=uuid.uuid4().hex) for condition in conditions],
                 match='AND', formula='', revision=uuid.uuid4().hex, formula_revision=uuid.uuid4().hex)
    _save(scope, model)


def current_filter_spec(key):
    _, model = _model(key)
    return {'conditions': model.get('applied_conditions', []), 'match': model['match']}


def _datetime_value(label, row, attribute, row_key, scope, model):
    """Keep one timestamp text field; the shell adds its inline date picker."""
    text_key = row_key+':'+attribute

    def from_text():
        row[attribute] = st.session_state[text_key]
        _save(scope, model)

    identifier = hashlib.sha256(text_key.encode()).hexdigest()[:20]
    with st.container(key='datetime_filter_'+identifier):
        return st.text_input(label, value=str(row.get(attribute, '')), key=text_key,
                             placeholder='YYYY-MM-DD HH:mm:ss', on_change=from_text)


def render_filters(frame, key, preview_only=False, allow_formula=False, expanded=False, compact_formula=False, chips=False):
    scope, model = _model(key)
    applied = []
    if not model['rows']:
        model['rows'] = [dict(id=uuid.uuid4().hex)]
    prefix = scope+':'+model['revision']
    conditions = []

    def update(row, attribute, widget_key):
        row[attribute] = st.session_state[widget_key]
        if attribute == 'choice' and row[attribute] != '自行輸入…':
            row['value'] = row[attribute]
        if attribute == 'field':
            for attr in ('op', 'value', 'upper', 'choice'):
                row.pop(attr, None)
            model['revision'] = uuid.uuid4().hex
        _save(scope, model)

    def edit_rows(identifier, add):
        if add and len(model['rows']) < 20:
            model['rows'].insert(next(i for i, r in enumerate(model['rows']) if r['id'] == identifier)+1,
                                 dict(id=uuid.uuid4().hex))
        elif not add:
            model['rows'] = [r for r in model['rows'] if r['id'] != identifier]
        _save(scope, model)

    def clear():
        model.update(rows=[], match='AND', formula='', revision=uuid.uuid4().hex, formula_revision=uuid.uuid4().hex)
        _save(scope, model)

    show_formula = allow_formula and model.get('show_formula', True)
    formula = model['formula'].strip() if show_formula else ''
    show_rows = not allow_formula or model['show_rows']
    rows = model['rows'] if show_rows else []
    active = bool(formula) or any(row.get('value') or row.get('choice') or row.get('op') in (*NULL_OPS, '為空字串', '非空字串') for row in rows)
    chip_slot = st.container(key='filter_chips_'+key) if chips else None
    # With chips the active conditions are already visible, so the builder stays folded.
    with st.expander('欄位條件篩選', expanded=expanded or (active and not chips)):
        if allow_formula:
            widget_key = prefix+':show_rows'
            st.toggle('使用下拉條件', value=show_rows, key=widget_key,
                      on_change=lambda: (model.update(show_rows=st.session_state[widget_key]), _save(scope, model)),
                      help='關閉後只套用手動算式。先前設定的下拉條件會保留，重新開啟即可繼續使用。')
            formula_key = prefix+':show_formula'
            st.toggle('使用手動條件算式', value=show_formula, key=formula_key,
                      on_change=lambda: (model.update(show_formula=st.session_state[formula_key]), _save(scope, model)),
                      help='關閉後保留現有算式，暫停使用這條條件。')
        if show_rows and (len(rows) > 1 or formula):
            match_key = prefix+':match'
            st.radio('條件組合', ['AND', 'OR'], index=0 if model['match'] == 'AND' else 1,
                     format_func=lambda value: '全部符合（AND）' if value == 'AND' else '任一符合（OR）',
                     horizontal=True, key=match_key,
                     on_change=lambda: (model.update(match=st.session_state[match_key]), _save(scope, model)))
        for index, row in enumerate(rows):
            with st.container(key='filter_row_'+row['id']):
                widths = [3, 2.2, 1.9, 1.9, 1.3] if row.get('op') == '介於' else [3, 2.2, 3.8, 1.3]
                columns = st.columns(widths, gap='small', vertical_alignment='bottom')
            row_key = prefix+':'+row['id']
            fields = frame.columns.tolist()
            if not fields:
                return frame, 'all'
            if row.get('field') not in fields:
                if row.get('field'):
                    st.warning(f"欄位 {row['field']} 不存在於目前資料，請重新選擇。")
                    if not preview_only:
                        return frame.iloc[:0], 'missing-field'
                else:
                    row['field'] = fields[0]
            with columns[0]:
                field = st.selectbox(f'條件 {index+1} 欄位', fields, index=fields.index(row['field']) if row['field'] in fields else None,
                                     key=row_key+':field',
                                     on_change=update, args=(row, 'field', row_key+':field'))
            if field is None:
                conditions.append(dict(field=row['field'], op=row.get('op', '等於')))
                continue
            kind = field_kind(frame[field])
            ops = operators(kind)
            op = row.get('op') if row.get('op') in ops else ops[0]
            with columns[1]:
                op = st.selectbox('運算子', ops, index=ops.index(op), key=row_key+':op', help=f'欄位型態：{kind}',
                                  on_change=update, args=(row, 'op', row_key+':op'))
            row['op'] = op
            condition = dict(field=field, op=op)
            custom_value = False
            with columns[2]:
                if op == '介於':
                    if kind == 'datetime':
                        value = _datetime_value('下限', row, 'value', row_key, scope, model)
                        with columns[3]:
                            upper = _datetime_value('上限', row, 'upper', row_key, scope, model)
                    else:
                        value = st.text_input('下限', value=str(row.get('value', '')), key=row_key+':value', help='包含下限。',
                                                     on_change=update, args=(row, 'value', row_key+':value'))
                        upper = columns[3].text_input('上限', value=str(row.get('upper', '')), key=row_key+':upper', help='包含上限；日期包含當天全部時間。',
                                                     on_change=update, args=(row, 'upper', row_key+':upper'))
                    condition.update(value=value, upper=upper)
                elif op not in (*NULL_OPS, '為空字串', '非空字串'):
                    categories = None
                    if kind == 'bool':
                        categories = ['true', 'false']
                    elif (kind == 'str' or isinstance(frame[field].dtype, pd.CategoricalDtype)) and op in ('等於', '不等於'):
                        categories = sorted({str(value) for value in frame[field].dropna().unique()})[:200]
                    if categories is not None:
                        current = str(row.get('value', ''))
                        choices = list(dict.fromkeys(['', *categories, *([current] if current else []), '自行輸入…']))
                        default = row.get('choice', current)
                        choice = st.selectbox('條件值', choices, index=choices.index(default) if default in choices else 0,
                                              key=row_key+':choice', on_change=update, args=(row, 'choice', row_key+':choice'))
                        if choice != '自行輸入…':
                            value = choice
                            row['value'] = choice
                        else:
                            custom_value = True
                            value = current
                    elif kind == 'datetime':
                        value = _datetime_value('條件值', row, 'value', row_key, scope, model)
                    else:
                        value = st.text_input('條件值', value=str(row.get('value', '')), key=row_key+':value',
                                              placeholder='YYYY-MM-DD HH:mm:ss' if kind == 'datetime' else '輸入條件值',
                                              on_change=update, args=(row, 'value', row_key+':value'))
                    condition['value'] = value
                else:
                    st.caption('不需要條件值')
            with columns[-1], st.container(key='filter_actions_'+row['id']):
                with st.container(key='filter_add_'+row['id']):
                    st.button('＋', key=row_key+':add', help='新增條件（最多 20 條）', disabled=len(model['rows']) >= 20,
                              on_click=edit_rows, args=(row['id'], True), use_container_width=True)
                with st.container(key='filter_remove_'+row['id']):
                    st.button('−', key=row_key+':remove', help='刪除此條件', on_click=edit_rows,
                              args=(row['id'], False), use_container_width=True)
            if custom_value:
                condition['value'] = st.text_input(f'條件 {index+1} 自訂值', value=current, key=row_key+':value',
                                                   on_change=update, args=(row, 'value', row_key+':value'))
            if op not in (*NULL_OPS, '為空字串', '非空字串') and (not (str(condition.get('value', '')) if kind == 'str' else str(condition.get('value', '')).strip()) or
                    op == '介於' and not str(condition.get('upper', '')).strip()):
                continue
            conditions.append(condition)
            applied.append((row['id'], condition))
        if show_formula:
            from code_editor import strategy_editor
            with st.container(key='research_filter_formula_'+scope):
                st.markdown('手動條件算式', help='支援欄位、四則運算、比較、and／or／not，以及 min、max、sqrt、log、exp、rolling_zscore。'
                            '算式視為一條條件，可與上方下拉條件一起使用。欄位優先採用完全相同的名稱，'
                            '找不到 price 時會使用當根 K 棒的 close。')
                identity = 'formula:'+scope
                draft = strategy_editor('手動條件算式', model['formula'], identity+':'+str(model['formula_revision']),
                                        key=identity, appearance=st.session_state.get('studio_appearance', 'light'),
                                        formula=True, compact_formula=compact_formula)
                if len(draft) <= 2000 and draft != model['formula']:
                    model['formula'] = draft
                    _save(scope, model)
                formula = model['formula'].strip()
            if formula:
                conditions.append({'expression': formula})
        with st.container(key='filter_clear_'+scope):
            _, footer = st.columns([3, 1], gap='small')
            with footer:
                st.button('清除條件', key=prefix+':clear', on_click=clear, use_container_width=True)
    model['applied_conditions'] = conditions
    if chip_slot is not None and applied:
        with chip_slot:
            for identifier, condition in applied:
                value = str(condition.get('value', ''))
                if condition['op'] == '介於':
                    value = f"{value} ~ {condition.get('upper', '')}"
                text = ' '.join(part for part in (str(condition['field']), condition['op'], value[:40]) if part)
                st.button(text+'  ✕', key=prefix+':chip:'+identifier, help='移除此條件', on_click=edit_rows,
                          args=(identifier, False))
    if not conditions:
        return frame, 'all'
    token = hashlib.sha256(json.dumps([model['match'], conditions], ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]
    try:
        if preview_only:
            fields = [condition['field'] for condition in conditions if 'field' in condition]
            missing = [field for field in fields if field not in frame]
            if missing:
                raise ValueError('請重新選擇不存在的篩選欄位：'+', '.join(map(str, missing)))
            if formula:
                from filter_expression import parse_expression
                _, referenced = parse_expression(formula, frame.columns)
                fields.extend(referenced.values())
            inputs = frame.loc[:, list(dict.fromkeys(fields))]
        else:
            inputs = frame
        filtered = apply_filters(inputs, conditions, model['match'])
    except ValueError as error:
        st.error(str(error))
        return frame.iloc[:0], token
    st.caption(f"條件篩選：{len(filtered):,} / {len(frame):,} 筆 · {len(conditions)} 個條件 · {model['match']}")
    return filtered, token
