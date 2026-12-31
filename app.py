"""Streamlit application: route complaints and watch for incidents."""
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from charts import MIN_DISTRICT_TOTAL, department_bars, district_heatmap
from demo_day import load_demo_day
from departments import HUMAN_REVIEW
from incidents import MIN_REPORTERS, WINDOW_HOURS, IncidentDetector
from router import CONFIDENCE_THRESHOLD, Router
from storage import ComplaintStore

EXAMPLES = {
    "Yol": "Sokağımızda iki aydır kocaman bir çukur var, arabamızın altı vuruyor.",
    "Su": "Sabahtan beri su kesintisi var, musluklar akmıyor.",
    "Gürültü": "Alt kattaki bar gece üçe kadar yüksek sesle müzik çalıyor.",
    "Belirsiz": "Belediyeden hiç memnun değilim, kimse ilgilenmiyor.",
}
MIN_LENGTH = 3   # "Su yok" gibi kısa şikayetler de geçerli
SUMMARY_PATH = Path(__file__).resolve().parent / "data/summary.csv"
ARCHIVE, LIVE = "Ankara arşivi", "Uygulamadaki kayıtlar"


@st.cache_resource(show_spinner="Model hazırlanıyor")
def get_router() -> Router:
    # Model bellekte bir kez tutulur, her tıklamada yeniden yüklenmez
    return Router.load()


@st.cache_resource(show_spinner="Anlam modeli hazırlanıyor, ilk açılışta indirilir")
def get_detector() -> IncidentDetector:
    return IncidentDetector(get_router())


def show_result(result) -> None:
    if result.topics:
        st.warning(f"**{HUMAN_REVIEW}**: Mesajda birden fazla sorun var. "
                   f"İlgili birimler: **{', '.join(result.topics)}**")
    elif result.department == HUMAN_REVIEW:
        st.warning(f"**{HUMAN_REVIEW}**: Şikayet belirsiz ya da model yeterince emin değil, bir görevli bakacak.")
    else:
        st.success(f"Yönlendirilen birim: **{result.department}**")

    st.write("**En olası sonuçlar**")
    for name, probability in result.ranking:
        st.progress(probability, text=f"{name}: %{probability * 100:.0f}")
    st.caption(f"En yüksek değer %{CONFIDENCE_THRESHOLD * 100:.0f} altındaysa karar insana kalır.")

    if result.key_words:
        st.write("**Tahmini en çok etkileyen kelimeler:** " + ", ".join(result.key_words))


def tidy(name: str) -> str:
    # "moda" ve " Moda " aynı mahalle sayılsın (Türkçe i/ı farkına dikkat ederek)
    words = name.split()
    return " ".join(w[0].replace("i", "İ").upper() + w[1:].replace("I", "ı").replace("İ", "i").lower()
                    for w in words)


def routing_tab(store: ComplaintStore) -> None:
    columns = st.columns(len(EXAMPLES))
    for column, (name, text) in zip(columns, EXAMPLES.items()):
        if column.button(f"Örnek: {name}", width="stretch"):
            st.session_state["complaint"] = text

    complaint = st.text_area("Şikayet metni", key="complaint", height=120)
    left, middle, right = st.columns(3)
    district = tidy(left.text_input("İlçe", value="Kadıköy"))
    neighborhood = tidy(middle.text_input("Mahalle", value="Moda"))
    reporter = right.text_input("Başvuru sahibi", value="Kişi 1").strip()

    if st.button("Yönlendir ve kaydet", type="primary"):
        if len(complaint.strip()) < MIN_LENGTH:
            st.error("Şikayeti biraz daha ayrıntılı yazın.")
        elif not (district and neighborhood and reporter):
            st.error("İlçe, mahalle ve başvuru sahibi boş bırakılamaz.")
        else:
            result = get_router().route(complaint)
            store.add(created_at=pd.Timestamp.now(), district=district,
                      neighborhood=neighborhood, reporter=reporter, text=complaint.strip(),
                      department=result.department, confidence=result.confidence)
            show_result(result)


def incidents_tab(store: ComplaintStore) -> None:
    st.write(f"Aynı mahallede {WINDOW_HOURS} saat içinde en az {MIN_REPORTERS} farklı kişi "
             "aynı sorunu yazarsa tek bir olay açılır.")
    load, clear, _ = st.columns([1, 1, 2])
    if load.button("Örnek günü yükle", width="stretch"):
        store.clear()
        load_demo_day(store, get_router(), pd.Timestamp.now())
    if clear.button("Kayıtları temizle", width="stretch"):
        store.clear()

    complaints = store.all()
    if complaints.empty:
        st.info("Henüz kayıt yok. Örnek günü yükleyin ya da ilk sekmeden şikayet ekleyin.")
        return

    incidents = get_detector().find(complaints, pd.Timestamp.now())
    first, second = st.columns(2)
    first.metric("Kayıtlı şikayet", len(complaints))
    second.metric("Açık olay", len(incidents))
    for incident in incidents:
        st.error(f"**{incident.district}, {incident.neighborhood}**: {incident.reporters} farklı kişi "
                 f"aynı sorunu bildirdi. İlgili birim: **{incident.department}**")
        st.dataframe(incident.complaints[["created_at", "reporter", "text"]], hide_index=True,
                     column_config={"created_at": st.column_config.DatetimeColumn("Saat", format="DD.MM HH:mm"),
                                    "reporter": "Başvuru sahibi", "text": "Şikayet"})
    if not incidents:
        st.success("Şu an olay görünmüyor.")
    with st.expander("Tüm şikayetler"):
        st.dataframe(complaints[["created_at", "district", "neighborhood", "reporter", "text", "department"]],
                     hide_index=True,
                     column_config={"created_at": st.column_config.DatetimeColumn("Saat", format="DD.MM HH:mm"),
                                    "district": "İlçe", "neighborhood": "Mahalle", "reporter": "Başvuru sahibi",
                                    "text": "Şikayet", "department": "Birim"})


def analysis_tab(store: ComplaintStore) -> None:
    source = st.radio("Veri", [ARCHIVE, LIVE], horizontal=True)
    if source == ARCHIVE:
        summary = pd.read_csv(SUMMARY_PATH)
    else:
        summary = store.all().groupby(["district", "department"]).size().rename("count").reset_index()
    if summary.empty:
        st.info("Henüz kayıt yok. Olaylar sekmesinden örnek günü yükleyebilirsiniz.")
        return

    district = st.selectbox("İlçe", ["Tümü"] + sorted(summary["district"].unique()))
    selected = summary if district == "Tümü" else summary[summary["district"] == district]
    total = selected["count"].sum()
    human = selected.loc[selected["department"] == HUMAN_REVIEW, "count"].sum()
    routed = selected[selected["department"] != HUMAN_REVIEW].groupby("department")["count"].sum()

    first, second = st.columns(2)
    first.metric("Şikayet", f"{total:,}".replace(",", "."))
    second.metric("Otomatik yönlenen", f"%{(1 - human / total) * 100:.0f}")
    if not routed.empty:
        st.write(f"En çok şikayet alan birim: **{routed.idxmax()}** ({routed.max()} şikayet)")
    st.subheader("Birimlere göre şikayet")
    st.altair_chart(department_bars(selected))

    if source == ARCHIVE:
        st.subheader("İlçelerin sorunları nasıl farklılaşıyor?")
        st.altair_chart(district_heatmap(summary))
        st.caption(f"Her sütun bir ilçenin şikayetlerinin dağılımıdır. En az {MIN_DISTRICT_TOTAL} şikayeti "
                   "olan ilçeler gösterilir. Birimler model tahminidir ve hata içerir. "
                   "Model bu şikayetlerin çoğuyla eğitildiği için otomatik yönlenme burada yüksek görünür, "
                   "ayrı test setinde %86'dır. "
                   "Veri seti ilçelerin tamamını temsil etmeyebilir.")


def main() -> None:
    st.set_page_config(page_title="Şikayet Yönlendirme")
    st.title("Şikayet Yönlendirme")
    store = ComplaintStore()
    routing, incidents, analysis = st.tabs(["Yönlendirme", "Olaylar", "Analiz"])
    with routing:
        routing_tab(store)
    with incidents:
        incidents_tab(store)
    with analysis:
        analysis_tab(store)


if __name__ == "__main__":
    main()
