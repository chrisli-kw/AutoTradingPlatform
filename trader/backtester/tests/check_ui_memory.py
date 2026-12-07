"""UI state checks use temporary preferences and generated records only."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import module_paths  # noqa: E402,F401  flat module names over the grouped folders
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preferences


class MemoryChecks(unittest.TestCase):
    def test_performance_layout_version_bypasses_an_existing_old_chart_cache(self):
        import pandas as pd
        import performance_panels as panels
        prices = pd.DataFrame(dict(open=[100.,101.], high=[102.,103.], low=[99.,100.], close=[101.,102.]),
                              index=pd.date_range('2026-01-01', periods=2))
        panels.price_panel.clear()
        try:
            with patch.object(panels, '_style', return_value={'layout': {'margin': {'t': 18}}}):
                old = panels.price_panel('cached-layout-fixture', 'light', 'warm', prices, layout_version=1)
            self.assertEqual(old['layout']['margin']['t'], 18)
            retained = panels.price_panel('cached-layout-fixture', 'light', 'warm', prices, layout_version=1)
            self.assertEqual(retained['layout']['margin']['t'], 18)
            updated = panels.price_panel('cached-layout-fixture', 'light', 'warm', prices,
                                         layout_version=panels.PERFORMANCE_LAYOUT_VERSION)
            self.assertEqual(updated['layout']['margin']['t'], 64)
        finally:
            panels.price_panel.clear()

    def test_all_widget_types_survive_navigation_and_new_session(self):
        script = '''
import streamlit as st
from filters import remembered_widget as widget
st.session_state['workspace_path']='synthetic-memory'
show=st.checkbox('Show',value=True)
if show:
    widget(st.selectbox,'Tool',['A','B'],key='study-tool-fixture')
    widget(st.multiselect,'Horizons',[5,60],accept_new_options=True,key='study-horizons-fixture')
    widget(st.text_input,'Start',key='study-start-fixture')
    widget(st.slider,'Bins',min_value=5,max_value=100,value=30,key='study-bins-fixture')
    widget(st.number_input,'Cost',min_value=0.,value=0.,key='study-cost-fixture')
    widget(st.toggle,'Daily',key='performance_show_daily')
    widget(st.radio,'Direction',['Entry','Exit'],key='reason_direction')
'''
        with tempfile.TemporaryDirectory() as directory, patch.object(preferences, 'FILTERS_PATH', Path(directory)/'ui.json'):
            app = AppTest.from_string(script).run()
            app.selectbox[0].select('B').run()
            app.multiselect[0].set_value([60, '360']).run()
            app.text_input[0].set_value('2026/08/01 09:12:34').run()
            app.slider[0].set_value(47).run()
            app.number_input[0].set_value(12.).run()
            app.toggle[0].set_value(True).run()
            app.radio[0].set_value('Exit').run()
            app.checkbox[0].set_value(False).run()
            app.checkbox[0].set_value(True).run()
            for current in (app, AppTest.from_string(script).run()):
                self.assertFalse(current.exception)
                self.assertEqual(current.selectbox[0].value, 'B')
                self.assertEqual(current.multiselect[0].value, [60, '360'])
                self.assertEqual(current.text_input[0].value, '2026/08/01 09:12:34')
                self.assertEqual(current.slider[0].value, 47)
                self.assertEqual(current.number_input[0].value, 12.)
                self.assertTrue(current.toggle[0].value)
                self.assertEqual(current.radio[0].value, 'Exit')


if __name__ == '__main__':
    unittest.main()
