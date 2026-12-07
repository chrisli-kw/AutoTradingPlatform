"""Compact sliders with synchronized step buttons and an editable value."""
import streamlit as st

from filters import remembered_widget


def adjustable_slider(container, label, minimum, maximum, default, step=1, *, key,
                      help=None, on_change=None, buttons=None, row_key=None):
    entry_key = key + '_entry'
    cast = type(default)

    def set_value(value):
        if value is not None:
            value = cast(round(max(minimum, min(maximum, value)), 8))
            st.session_state[key] = value
            st.session_state.setdefault('_filter_widget_drafts', {})[key] = value
        st.session_state[entry_key] = st.session_state[key]
        if on_change:
            on_change()

    less_key, more_key = buttons or (key + '_less', key + '_more')
    with container, st.container(key=row_key or 'slider_adjust_' + key):
        st.markdown(label, help=help)
        with st.container(key='slider_controls_' + key):
            less, track, more, entry = st.columns([1, 7, 1, 3], gap='small', vertical_alignment='center')
            value = remembered_widget(track.slider, label, min_value=minimum, max_value=maximum, value=default,
                                      step=step, key=key, label_visibility='collapsed',
                                      on_change=lambda: set_value(st.session_state[key]))
            st.session_state[entry_key] = value
            less.button('−', key=less_key, help=f'減少{label}', disabled=value <= minimum,
                        on_click=set_value, args=(value-step,))
            more.button(r'\+', key=more_key, help=f'增加{label}', disabled=value >= maximum,
                        on_click=set_value, args=(value+step,))
            entry.number_input(label, min_value=minimum, max_value=maximum, value=None,
                               step=step, key=entry_key, label_visibility='collapsed',
                               on_change=lambda: set_value(st.session_state[entry_key]))
    return value


def position_slider(label, options, *, key, help=None):
    entry_key = key + '_entry'

    def set_value(value):
        if value in options:
            st.session_state[key] = value
            st.session_state.setdefault('_filter_widget_drafts', {})[key] = value

    def type_value():
        value = st.session_state[entry_key].strip()
        try:
            set_value('全部' if value in ('', '全部') else int(value))
        except ValueError:
            pass

    st.markdown(label, help=help)
    with st.container(key='slider_controls_' + key):
        less, track, more, entry = st.columns([1, 7, 1, 3], gap='small', vertical_alignment='center')
        amount = remembered_widget(track.select_slider, label, options, key=key, label_visibility='collapsed')
        index = options.index(amount)
        st.session_state[entry_key] = str(amount)
        less.button('−', key='position_qty_less', help='減少一格', disabled=index == 0,
                    on_click=set_value, args=(options[max(0, index-1)],))
        more.button(r'\+', key='position_qty_more', help='增加一格', disabled=index == len(options)-1,
                    on_click=set_value, args=(options[min(len(options)-1, index+1)],))
        entry.text_input(label, key=entry_key, label_visibility='collapsed', on_change=type_value)
    return amount
