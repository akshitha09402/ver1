import io

import streamlit as st
from PIL import Image

import breed_core


@st.cache_data(show_spinner=False, ttl=60 * 60)
def _wikipedia_summary(title: str) -> dict:
    return breed_core.wikipedia_summary(title)


@st.cache_data(show_spinner=False, ttl=60 * 60 * 6)
def _feed_items_from_google(breed_label: str) -> dict:
    return breed_core.feed_items_from_google(breed_label)


st.set_page_config(page_title="Breed Detector (TFLite)", page_icon="🐄", layout="centered")

st.title("Cattle/Buffalo Breed Detector")
st.caption("Upload an image → get breed prediction + confidence (TFLite).")

with st.sidebar:
    st.header("Settings")
    threshold = st.slider("Confidence threshold", min_value=0.0, max_value=1.0, value=0.75, step=0.01)
    top_k = st.slider("Show top‑k", min_value=3, max_value=10, value=5, step=1)
    st.subheader("Input preprocessing")
    preprocessing = st.selectbox(
        "Preprocessing mode",
        options=[
            "efficientnet",
            "scale_0_1",
            "raw_0_255",
        ],
        index=0,
        help=(
            "If predictions look consistently wrong, this is often the reason. "
            "Try the three modes and keep the one that gives the best results."
        ),
    )
    st.subheader("Label mapping")
    labels_source = st.radio(
        "Labels source",
        options=["auto", "labels.txt", "class_indices.json"],
        index=0,
        help=(
            "If predictions are consistently shifted (A shows as B), it's almost always a label-order issue. "
            "`class_indices.json` is the most reliable if you have it from training."
        ),
    )


if not breed_core.MODEL_PATH.exists() or not breed_core.LABELS_PATH.exists():
    st.error("Missing model files.")
    st.markdown(
        f"""
Place these files, then reload:

- `{breed_core.MODEL_PATH.as_posix()}`
- `{breed_core.LABELS_PATH.as_posix()}`
"""
    )
    st.stop()


try:
    labels = breed_core.resolve_labels(labels_source)
except Exception as e:
    st.error(f"Failed to load labels: {e}")
    st.stop()

interpreter = None
input_details = None
output_details = None
interpreter_error = None
try:
    interpreter, input_details, output_details = breed_core.get_interpreter_bundle()
except Exception as e:
    interpreter_error = str(e)

with st.expander("Debug: model + labels", expanded=False):
    st.write("Labels count:", len(labels))
    st.write("First 15 labels:", labels[:15])
    if input_details is not None:
        st.write("TFLite input dtype/shape:", input_details[0]["dtype"], input_details[0]["shape"].tolist())
        st.write("TFLite output dtype/shape:", output_details[0]["dtype"], output_details[0]["shape"].tolist())

uploaded = st.file_uploader("Upload an image (jpg/png/webp)", type=["jpg", "jpeg", "png", "webp"])

if uploaded is None:
    st.info("Waiting for an image upload.")
    st.stop()

raw_bytes = uploaded.read()
image = Image.open(io.BytesIO(raw_bytes))

st.image(image, caption="Uploaded image", use_container_width=True)

if interpreter is None:
    st.error(
        "Model inference runtime is not available in this deploy environment. "
        "This host is currently using Python 3.14, but common TFLite runtimes for this app "
        "require older Python versions."
    )
    if interpreter_error:
        st.caption(f"Runtime details: {interpreter_error}")
    st.markdown(
        "To run full predictions, deploy on a host where you can choose Python 3.11 "
        "(for example Render/Railway/Hugging Face Docker Space), or run locally."
    )
    st.stop()

with st.spinner("Running inference..."):
    x = breed_core.preprocess_image(image, preprocessing=preprocessing)
    probs = breed_core.predict(interpreter, input_details, output_details, x)

if probs.ndim != 1 or probs.shape[0] != len(labels):
    st.error(
        f"Model output shape {tuple(probs.shape)} does not match labels count ({len(labels)}). "
        "Make sure you are using the correct `labels.txt` for this model."
    )
    st.stop()

top = breed_core.top_k(probs, labels, k=top_k)
best = top[0]

col1, col2 = st.columns(2)
with col1:
    st.metric("Prediction", best.label)
with col2:
    st.metric("Confidence", f"{best.confidence * 100:.2f}%")

if best.confidence < threshold:
    st.warning(
        f"Low confidence (below {threshold:.2f}). Showing top‑{len(top)} predictions instead of accepting a single answer."
    )

st.subheader("Top predictions")
st.dataframe(
    {
        "label": [p.label for p in top],
        "confidence": [round(p.confidence, 6) for p in top],
        "confidence_%": [round(p.confidence * 100, 2) for p in top],
    },
    use_container_width=True,
    hide_index=True,
)

st.subheader("Feed items for this breed")
st.caption("Shows likely feed items using Google search snippets.")

feed = _feed_items_from_google(best.label)
if feed.get("ok") and feed.get("items"):
    st.write(f"Recommended feed items for **{best.label.replace('_', ' ')}**:")
    for item in feed["items"]:
        st.markdown(f"- {item}")
else:
    st.warning(
        "Could not fetch reliable feed items from Google right now "
        "(network/rate-limit/anti-bot). Showing a safe generic list."
    )
    generic_items = breed_core.GENERIC_FEED_ITEMS
    st.write(f"Generic feed items for **{best.label.replace('_', ' ')}**:")
    for item in generic_items:
        st.markdown(f"- {item}")

st.markdown(f"[Open Google feed search]({breed_core.google_search_link(feed['query'])})")

with st.expander("Breed description (reference summary)", expanded=False):
    wiki = _wikipedia_summary(best.label.replace("_", " "))
    if wiki.get("ok") and (wiki.get("extract") or "").strip():
        st.write(wiki.get("title", best.label))
        st.write(wiki.get("extract"))
    else:
        st.info(
            "No reference summary found for this exact breed label. "
            "You can still use the nutrition panel above."
        )
