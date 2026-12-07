"""Score-weight popover shared by field research and the backtest composite score.

Weights always total exactly 100%: editing one redistributes the others in
proportion.  Changes apply at once as a session draft; 「儲存權重」 writes them
to the workspace's preferences and 「恢復預設」 restores the defaults.
"""
import streamlit as st

from preferences import load_filter_preferences, save_filter_preferences


def balance_weights(weights, defaults, index=None, value=None):
    """Allocate exactly 100 percentage points, keeping the edited weight fixed."""
    units = [round(weight*100) for weight in weights]
    remaining = [position for position in range(len(units)) if position != index]
    budget = 10_000
    if index is not None:
        units[index] = round(min(100., max(0., value))*100)
        budget -= units[index]
    proportions = [units[position] for position in remaining]
    if not any(proportions):
        proportions = [defaults[position] for position in remaining]
    total = sum(proportions)
    allocations = [divmod(budget*weight, total) for weight in proportions]
    spare = budget - sum(points for points, _ in allocations)
    priority = sorted(range(len(allocations)), key=lambda position: -allocations[position][1])
    for i, position in enumerate(remaining):
        units[position] = allocations[i][0] + (i in priority[:spare])
    return [unit/100 for unit in units]


def _valid(saved, count):
    return isinstance(saved, list) and len(saved) == count and all(
        type(value) in (int, float) and 0 <= value <= 100 for value in saved)


def saved_weights(scope, defaults, fallback=None):
    """Current weights (session draft, then saved, then fallback/defaults) without rendering controls."""
    draft = st.session_state.get('_'+scope+':balanced')
    if draft is not None:
        return draft
    saved = load_filter_preferences(scope).get('weights', [])
    if not _valid(saved, len(defaults)):
        saved = fallback if fallback is not None and _valid(list(fallback), len(defaults)) else defaults
    return balance_weights(list(saved), defaults)


def weight_editor(scope, labels, defaults, key, fallback=None, use_container_width=False):
    """Render the 「評分權重」 popover and return the current weights (percent, total 100)."""
    draft_key = '_'+scope+':balanced'
    if draft_key not in st.session_state:
        st.session_state[draft_key] = list(saved_weights(scope, defaults, fallback))
    draft = st.session_state[draft_key]
    number_keys = [scope+':balanced:number:'+str(index) for index in range(len(labels))]
    slider_keys = [scope+':balanced:slider:'+str(index) for index in range(len(labels))]

    def set_weights(weights):
        draft[:] = weights
        for number, slider, value in zip(number_keys, slider_keys, draft):
            st.session_state[number] = float(value)
            st.session_state[slider] = float(value)

    def set_weight(index, value):
        set_weights(draft if value is None else balance_weights(draft, defaults, index, value))

    def change(index, source):
        set_weight(index, st.session_state[source])

    def step(index, amount):
        set_weight(index, draft[index]+amount)

    def reset():
        set_weights(balance_weights(list(defaults), defaults))

    with st.popover('評分權重', use_container_width=use_container_width), st.container(key=key+'_weights_panel'):
        with st.container(key=key+'_weight_help'):
            st.markdown('**權重總和 100.00%**\n\n調整一項，其餘權重會按比例分配。')
        for index, name in enumerate(labels):
            numeric, sliding = number_keys[index], slider_keys[index]
            st.session_state.setdefault(numeric, float(draft[index]))
            st.session_state.setdefault(sliding, float(draft[index]))
            with st.container(key=f'{key}_weight_row_{index}'):
                label, less, track, more, entry = st.columns([1.3, .35, 2, .35, 1], gap='small',
                                                             vertical_alignment='center')
                label.markdown(name)
                less.button('−', key=scope+f':less:{index}', on_click=step, args=(index, -1),
                            disabled=draft[index] <= 0, help=f'{name}權重減少 1')
                track.slider(name+'權重滑桿', 0., 100., step=.01, format='%.2f', key=sliding,
                             label_visibility='collapsed', on_change=change, args=(index, sliding))
                more.button(r'\+', key=scope+f':more:{index}', on_click=step, args=(index, 1),
                            disabled=draft[index] >= 100, help=f'{name}權重增加 1')
                entry.number_input(name, min_value=0., max_value=100., step=.01, format='%.2f',
                                   value=None, key=numeric, label_visibility='collapsed',
                                   on_change=change, args=(index, numeric))
        with st.container(key=key+'_weight_actions'):
            reset_column, save_column = st.columns(2, gap='small', vertical_alignment='center')
            reset_column.button('恢復預設', on_click=reset, key=scope+':reset')
            if save_column.button('儲存權重', key=scope+':save', type='primary'):
                try:
                    save_filter_preferences(scope, {'weights': list(draft)})
                    st.toast('評分權重已儲存')
                except OSError as error:
                    st.error(f'權重儲存失敗：{error}')
    return draft
