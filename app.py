import streamlit as st
import tempfile
from image_processing import send_message_with_image


st.set_page_config(
    page_title="Image Description App",
    layout="centered"
)

st.title("Image Description with Claude")
st.caption("Upload an image and get a smart description using Claude Vision")

st.divider()


uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "webp"]
)

prompt = st.text_input(
    "Prompt (optional)",
    value="Describe this image in detail."
)


if uploaded_file:
    st.image(uploaded_file, caption="Uploaded Image")

    if st.button("✨ Generate Description"):
        with st.spinner("Analyzing image..."):

            with tempfile.NamedTemporaryFile(delete=False, suffix=f".{uploaded_file.type.split('/')[-1]}") as tmp:
                tmp.write(uploaded_file.getbuffer())
                tmp_path = tmp.name

            try:
                result = send_message_with_image(tmp_path, prompt)
                st.success("Done!")
                st.write(result)

            except Exception as e:
                st.error(f"Error: {e}")
