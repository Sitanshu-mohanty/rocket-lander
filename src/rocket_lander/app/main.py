"""Streamlit entry point. Start it with ``rocket-lander app``."""

import streamlit as st

from rocket_lander.app import theme

st.set_page_config(page_title="Rocket Lander", page_icon=":material/rocket_launch:", layout="wide")
theme.apply()

pages = [
    st.Page("views/home.py", title="Home", icon=":material/home:", default=True),
    st.Page("views/playground.py", title="Playground", icon=":material/tune:"),
    st.Page("views/watch.py", title="Watch", icon=":material/play_circle:"),
    st.Page("views/compare.py", title="Compare", icon=":material/insights:"),
    st.Page("views/fly.py", title="Fly it yourself", icon=":material/sports_esports:"),
]
st.navigation(pages, position="top").run()
