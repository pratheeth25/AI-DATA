import io
import hashlib
import pandas as pd
import streamlit as st
import plotly.express as px
from config import DATA
from core.detectors import analyze
from core.profiler import identifier
from core.repair import apply, candidates, removed_rows
from gateway.llm_gateway import available, request
from gateway.router import models
from agents.repair_agent import propose, GUIDE
from schemas import Plan
from utils.evaluation import metrics
from utils.benchmark_cli import benchmark
import json

st.set_page_config("AI Data Quality", page_icon="🧹", layout="wide")
s = st.session_state
s.setdefault("history", [])
s.setdefault("version", 0)
from learning_ui import settings, sources
from agents.retrieval import retrieve, augment
names = available()
extra = settings(names or [])
small, large = models(names or [])
choices = ["Auto","Small Model","Large Model"]
teal = "#087f76"


def load(df, label, demo=False):
    if df.empty:
        raise ValueError("The file contains no records.")
    customers = pd.read_csv(DATA/"customers.csv").customer_id if demo else None
    report = analyze(df, customers)
    s.update(original=df, df=df, label=label, demo=demo, customers=customers,
             before=report, report=report, plan=[], aside=None, version=s.version+1)
    s.pop("last_plan",None)
    s.trace = []


def bars(table,x,y):
    fig = px.bar(table,x=x,y=y,color_discrete_sequence=[teal],text_auto=".1f")
    fig.update_layout(height=280,margin=dict(t=20,b=10,l=10,r=10))
    st.plotly_chart(fig,width="stretch")


def show_call(log):
    st.caption(f"{log['model']} · {log['route']} · {log['seconds']:.2f} s")
    if log["error"]:
        st.warning(log["error"])
    if log["response"]:
        with st.expander("Raw model response"):
            st.code(log["response"],language="json")


def cards(values):
    for col,(name,value) in zip(st.columns(len(values)),values.items()):
        col.metric(name,value,border=True)


st.title("AI Data Quality")
st.caption("Upload a CSV, inspect the findings and approve the changes you want.")
overview, findings, repair, gateway = st.tabs(["Overview","Data Issues","AI Repair","LLM Gateway"])
with overview:
    left,right = st.columns([3,1],vertical_alignment="center")
    upload = left.file_uploader("Upload a CSV",type="csv")
    demo_click = right.button("Load Demo Dataset",type="primary",width="stretch")
    try:
        digest = hashlib.sha256(upload.getbuffer()).hexdigest() if upload else None
        if demo_click or ("df" not in s and not upload):
            load(pd.read_csv(DATA/"orders.csv"),"Supply chain · orders.csv",True)
            s.upload_id = digest
        elif upload and digest != s.get("upload_id"):
            raw = io.BytesIO(upload.getvalue())
            headers = pd.read_csv(raw,nrows=0).columns
            raw.seek(0)
            types = {c:str for c in headers if identifier(c)}
            frame = pd.read_csv(raw,low_memory=False,dtype=types,keep_default_na=False,na_values=[""])
            load(frame.replace(r"^\s*$",float("nan"),regex=True),upload.name)
            s.upload_id = digest
        elif not upload:
            s.upload_id = None
    except Exception as exc:
        st.error(f"Unable to analyze file. {exc}")
        st.stop()
    if "df" not in s:
        st.stop()
    df, report = s.df, s.report
    issues = report["issues"]
    scores = report["scores"]
    anomalies = sorted({r for i in issues if i["dimension"]=="Review" for r in i["rows"]})
    st.subheader(s.label)
    cards({"Quality score":f"{scores['Overall']:.2f} / 100","Total records":f"{len(df):,}",
           "Issue groups":len(issues),"Anomalous rows":len(anomalies)})
    a,b = st.columns([2,3])
    with a:
        st.markdown("#### Quality dimensions")
        bars(pd.DataFrame(list(scores.items())[1:],columns=["Dimension","Score"]),"Dimension","Score")
    with b:
        st.markdown(f"#### Preview · {df.shape[1]} columns")
        st.dataframe(df.head(100),height=280)
    st.caption("Overall averages four percentages. Completeness measures populated cells. Uniqueness excludes repeat copies. Validity and consistency each count rows passing all corresponding rules. Review flags do not reduce the score.")
    with st.expander("Column profiles and descriptive statistics"):
        st.dataframe(report["fields"],hide_index=True)
        st.dataframe(report["stats"])
        if report["categories"]:
            c = st.selectbox("Category frequencies",list(report["categories"]))
            st.dataframe(report["categories"][c])
    if s.demo:
        with st.expander("Detection accuracy · original demo rows"):
            st.caption("Each detector is compared with its own injected row labels. Related errors and natural outliers can generate additional findings.")
            st.dataframe(metrics(s.before["issues"]),hide_index=True)

with findings:
    a,b = st.columns(2)
    severity = a.multiselect("Severity",["High","Medium"])
    method = b.multiselect("Detection method",["Rule","IQR","ML"])
    subset = [i for i in issues if (not severity or i["severity"] in severity)
              and (not method or i["method"] in method)]
    if subset:
        st.dataframe(pd.DataFrame([dict(Issue=i["kind"],Columns=", ".join(i["columns"]),
            Severity=i["severity"],Method=i["method"],Records=len(i["rows"]),
            Example=i["example"]) for i in subset]),hide_index=True)
        pick = st.selectbox("Inspect affected records · zero-based source index",range(len(subset)),
                            format_func=lambda j: subset[j]["kind"]+" · "+", ".join(subset[j]["columns"][:3]))
        st.dataframe(df.loc[subset[pick]["rows"]])
    else:
        st.info("No matching issues.")
    st.markdown("#### Missing values")
    bars(report["fields"],"Column","Missing")
    nums = report["nums"]
    if len(nums.columns):
        a,b = st.columns(2)
        x = a.selectbox("Distribution",list(nums))
        a.plotly_chart(px.box(nums,y=x,color_discrete_sequence=[teal]),width="stretch")
        if (nums.nunique()>1).sum() >= 2 and len(nums) >= 20:
            y = b.selectbox("Compare with",list(nums),index=min(1,len(nums.columns)-1))
            b.caption("Isolation Forest highlights unusually high anomaly scores. Review flags before acting.")
            flags = {r for i in issues if i["method"]=="ML" for r in i["rows"]}
            b.plotly_chart(px.scatter(nums,x=x,y=y,color=["ML review" if j in flags else "Typical" for j in nums.index],
                 color_discrete_map={"Typical":teal,"ML review":"#d86435"},opacity=.6),width="stretch")

with repair:
    st.caption("Use rule-based repairs for all available fixes or ask AI to prioritize up to three. A reviewer checks proposals that remove rows, convert numbers or discard times.")
    mode = st.selectbox("Repair model",choices)
    st.caption(f"Small · {small or 'unavailable'}     /     Large · {large or 'unavailable'}")
    a,b = st.columns(2)
    ai = a.button("Generate AI Repair Plan",type="primary",disabled=not (small or large))
    rules = b.button("Show rule-based repairs")
    if ai or rules:
        count = len(s.history)
        with st.spinner("Checking repair options…"):
            s.trace = []
            s.plan,s.source = propose(df,report,s.history,names or [],mode,offline=rules,
                                      router=s.router,extra=extra,trace=s.trace)
        s.version += 1
        s.last_plan = s.history[count:]
    if s.get("trace"):
        with st.expander("Agent decisions and retrieved evidence"):
            for role,detail in s.trace:
                st.markdown(f"**{role}**")
                if isinstance(detail,list):
                    sources(detail)
                else:
                    st.text(detail)
    for log in s.get("last_plan",[]):
        show_call(log)
    if s.plan:
        st.subheader(s.source)
        options = candidates(df,report)
        approved = []
        for j,r in enumerate(s.plan):
            rows = options[(r.operation,r.column)]
            desc,risk = GUIDE[r.operation]
            if st.checkbox(f"{r.operation} · {r.column} · {len(rows):,} findings · {risk} risk",
                           key=f"approve{s.version}_{j}",help=desc):
                approved.append(r)
            st.caption(desc if desc==r.explanation else desc+" Suggested reason — "+r.explanation)
        removed = removed_rows([(r.operation,r.column) for r in approved],options)
        if removed:
            st.warning(f"These actions set aside {len(removed):,} unique rows before edits. "
                       f"{len(df)-len(removed):,} rows will remain.")
            with st.expander("Preview rows to set aside"):
                st.dataframe(df.loc[removed])
        if st.button("Apply Approved Repairs",disabled=not approved or len(removed)==len(df),type="primary"):
            try:
                clean,removed,updated = apply(df,report,Plan(recommendations=approved),s.customers)
                s.update(df=clean,report=updated,aside=pd.concat([s.aside,removed]) if s.aside is not None else removed,
                         plan=[],last_plan=[],trace=[],version=s.version+1)
                st.rerun()
            except (ValueError,TypeError,OverflowError) as exc:
                st.error(str(exc))
    elif ai or rules:
        st.info(s.source)
    if s.aside is not None:
        st.subheader("Validation results")
        st.dataframe(pd.DataFrame({"Original":s.before["scores"],"Cleaned":scores}).round(3))
        st.download_button("Download cleaned CSV",df.to_csv(index=False),"cleaned.csv","text/csv")
        if len(s.aside):
            st.download_button(f"Download {len(s.aside)} set-aside rows",s.aside.to_csv(index=True,index_label="source_index"),"removed.csv","text/csv")
    if st.button("Reset dataset"):
        load(s.original,s.label,s.demo)
        st.rerun()

with gateway:
    st.subheader("Local Ollama")
    if names is None:
        st.warning("Ollama offline. Profiling and rule-based repairs remain available.")
    else:
        st.success("Connected · "+(", ".join(names) or "No models installed"))
    st.button("Refresh connection")
    st.markdown("#### Prompt playground")
    st.caption("Ask a general data question or use your sidebar notes. The playground does not read the uploaded CSV.")
    choice = st.radio("Routing",choices,horizontal=True)
    prompt = st.text_area("Prompt","Explain why duplicate orders distort revenue.",max_chars=1500)
    if st.button("Run prompt",disabled=not (small or large) or not prompt.strip()):
        s.hits = retrieve(prompt,extra)
        result = request(augment(prompt,s.hits),s.history,names,choice,router=s.router,task=prompt)
        s.play = (result.answer if result else "",s.history[-1])
    if "play" in s:
        answer,log = s.play
        st.text(answer)
        with st.expander("Retrieved passages"):
            sources(s.get("hits",[]))
        show_call(log)
    with st.expander("Optional benchmark · five tasks per model"):
        if st.button("Run 10 local requests",disabled=not (small and large)):
            with st.spinner("Testing both models without retries…"):
                s.bench = pd.DataFrame(benchmark(s.history,names))
                s.saved_at = None
        if "bench" not in s and (DATA/"benchmark.json").exists():
            saved = json.loads((DATA/"benchmark.json").read_text())
            s.saved_at = saved["history"][0]["time"]
            s.bench = pd.DataFrame(saved["results"])
        if "bench" in s:
            if s.get("saved_at"):
                st.caption("Saved local run · "+s.saved_at)
            st.caption("Mean latency in seconds and fractions of valid and correct responses. Correctness requires the exact operation and column.")
            st.dataframe(s.bench.groupby("model")[["seconds","valid","correct"]].mean())
            st.dataframe(s.bench,hide_index=True)
    hist = pd.DataFrame(s.history)
    cards({"Total requests":len(hist),"Average latency":f"{hist.seconds.mean():.2f} s" if len(hist) else "—",
           "Success rate":f"{hist.success.mean():.1%}" if len(hist) else "—"})
    if len(hist):
        bars(hist.model.value_counts().rename_axis("Model").reset_index(name="Requests"),"Model","Requests")
        st.dataframe(hist.iloc[::-1],hide_index=True)

