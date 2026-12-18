import pandas as pd
import streamlit as st
from config import DATA
from gateway.learning import base, tune
from gateway.router import models, route


def sources(hits):
    if not hits:
        st.caption("No relevant passages found.")
    for title, passage, score in hits:
        st.caption(f"{title} · similarity {score:.3f}")
        st.text(passage)


def settings(names):
    s = st.session_state
    if "router" not in s:
        s.router = base()
        s.training = []
    with st.sidebar:
        st.header("AI Data Quality")
        st.caption("Optional settings · Leave both closed for normal cleaning.")
        with st.expander("Give the AI a reference guide"):
            st.write("Add rules the AI should consult when explaining or suggesting repairs.")
            sample = (DATA/"sample-guide.md").read_text(encoding="utf-8-sig")
            use_sample = st.checkbox("Use sample order guide")
            if use_sample:
                st.text(sample)
                st.info("Try this in LLM Gateway with Large Model selected.")
                st.code("Where should duplicate orders with different totals go?",wrap_lines=True)
            st.download_button("Download sample guide",sample,"sample-guide.md")
            file = st.file_uploader("Your own guide (replaces sample)",type=["txt","md"])
            extra = sample if use_sample else ""
            if file:
                try:
                    extra = file.getvalue().decode("utf-8-sig")
                    if len(extra)>30000:
                        st.warning("Only the first 30,000 characters are indexed.")
                except UnicodeError:
                    st.error("Save the file as UTF-8.")
            st.caption("Matching passages go to local Ollama. The guide cannot change automatic checks or enforce a policy.")
        with st.expander("Teach Auto which model to use"):
            st.write("If Auto keeps choosing the wrong model for similar questions, give it an example. For a one-time choice, select the model in LLM Gateway.")
            small,large = models(names)
            st.caption(f"Small · {small or 'unavailable'} · faster explanations")
            st.caption(f"Large · {large or 'unavailable'} · more detailed reasoning")
            probe = st.text_input("Example question","Explain duplicates",max_chars=1500)
            tier = st.radio("Which model should Auto prefer?",["small","large"],horizontal=True)
            st.caption("Try choosing large for “Explain duplicates”, then save and compare below.")
            batch = st.file_uploader("Or import examples from CSV",type=["csv"])
            if batch:
                st.caption("Only the uploaded examples will be used. The text above is for testing.")
            if st.button("Learn from CSV" if batch else "Save preference",disabled=not batch and not probe.strip()):
                try:
                    rows = [(probe,tier)]
                    if batch:
                        batch.seek(0)
                        table = pd.read_csv(batch,nrows=501)
                        rows = list(table[["prompt","tier"]].itertuples(index=False,name=None))
                    s.router = tune(s.router,rows)
                    s.training.extend(rows)
                    st.success(f"Learned from {len(rows)} example(s) for this session.")
                except (KeyError,TypeError,ValueError,UnicodeError) as exc:
                    st.error(f"Use a CSV with prompt and tier columns. {exc}")
            if probe.strip():
                original = route(probe,names,router=base())[0]
                current = route(probe,names,router=s.router)[0]
                st.markdown("**Auto preview for this question**")
                if current:
                    st.text(f"Default  →  {original}\nNow      →  {current}")
                    if not (small and large):
                        st.caption("Only one model is available. Auto will use it for both choices.")
                else:
                    st.caption("Connect Ollama to preview the actual model.")
            st.caption("This changes model selection for similar prompts. It never retrains Qwen or Llama. Test the question in LLM Gateway using Auto.")
            if st.button("Reset preferences"):
                s.router = base()
                s.training = []
                st.rerun()
            st.download_button("Download sample routing CSV",(DATA/"sample-routing.csv").read_bytes(),"sample-routing.csv")
            if s.training:
                st.download_button("Export my examples",pd.DataFrame(s.training,columns=["prompt","tier"]).to_csv(index=False),"router.csv")
    return extra
