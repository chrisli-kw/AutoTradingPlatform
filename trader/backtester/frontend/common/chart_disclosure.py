"""Persist chart disclosures without rendering the content of closed cards."""
import hashlib

import streamlit as st

from preferences import load_filter_preferences, save_filter_preferences


class ChartDisclosure:
    def __init__(self, group):
        self.group = group
        workspace = str(st.session_state.get('workspace_path', ''))
        self.scope = 'chart-disclosure:'+hashlib.sha256((workspace+'\0'+group).encode()).hexdigest()
        if self.scope not in st.session_state:
            saved = load_filter_preferences(self.scope).get('open', [])
            st.session_state[self.scope] = {key for key in saved if isinstance(key, str)} if isinstance(saved, list) else set()
        self.opened = st.session_state[self.scope]

    def set_open(self, keys, expanded):
        if expanded:
            self.opened.update(keys)
        else:
            self.opened.difference_update(keys)
        try:
            save_filter_preferences(self.scope, {'open': sorted(self.opened)})
        except OSError as error:
            st.warning(f'展開狀態未儲存：{error}')

    def bulk(self, keys):
        expanded = self.opened.issuperset(keys)
        with st.container(key=self.group+'_chart_bulk'):
            st.button('關閉全部' if expanded else '展開全部', key=self.group+'_bulk_action',
                      on_click=self.set_open, args=(keys, not expanded))

    def heading(self, key, label, help=None, state_key=None):
        state_key = state_key or key
        expanded = state_key in self.opened
        with st.container(key=f'{self.group}_disclosure_{key}'):
            st.markdown('##### '+label, help=help)
            action = '關閉' if expanded else '展開'
            arrow = '⌃' if expanded else '⌄'
            st.button(f'{arrow} {action} {label}', key=f'{self.group}_toggle_{key}',
                      on_click=self.set_open, args=([state_key], not expanded),
                      use_container_width=True)
        return expanded
