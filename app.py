import re
import threading

import streamlit as st
from huggingface_hub import hf_hub_download
from llama_cpp import Llama

REPO = "bartowski/Qwen_Qwen3-0.6B-GGUF"
FILE = "Qwen_Qwen3-0.6B-Q4_K_M.gguf"
HISTORY = 6      # عدد الرسائل السابقة التي يتذكرها
MAX_TOKENS = 300  # أقصى طول للجواب

st.set_page_config(page_title="محادثة Qwen3", page_icon="💬")
st.markdown("<style>.stChatMessage {direction: rtl; text-align: right;}</style>", unsafe_allow_html=True)
st.title("💬 محادثة مع Qwen3 0.6B")
st.caption("نموذج صغير للتجربة: قد يخطئ أو يختلق معلومات. لا تكتب بيانات شخصية.")


@st.cache_resource(show_spinner="جاري تحميل النموذج (أول مرة فقط) ...")
def load_model():
    path = hf_hub_download(REPO, FILE)
    # قفل واحد لأن النموذج مشترك بين الزوار ولا يعالج طلبين معاً
    return Llama(model_path=path, n_ctx=2048, n_threads=2, verbose=False), threading.Lock()


model, lock = load_model()
messages = st.session_state.setdefault("messages", [])

if st.sidebar.button("🗑️ محادثة جديدة"):
    messages.clear()

for m in messages:
    st.chat_message(m["role"]).write(m["content"])


def clean(text):
    """إخفاء قسم التفكير الخاص بـ Qwen3."""
    return re.sub(r"<think>.*?(</think>|$)", "", text, flags=re.S).strip()


if prompt := st.chat_input("اكتب سؤالك", max_chars=1000):
    messages.append({"role": "user", "content": prompt})
    st.chat_message("user").write(prompt)

    # /no_think يوقف وضع التفكير ليكون الرد أسرع
    system = {"role": "system", "content": "أنت مساعد مفيد. أجب باختصار وبلغة المستخدم. /no_think"}
    with st.chat_message("assistant"):
        box, raw = st.empty(), ""
        box.write("⏳ ...")
        try:
            with lock:
                stream = model.create_chat_completion(
                    messages=[system] + messages[-HISTORY:], max_tokens=MAX_TOKENS,
                    temperature=0.7, top_p=0.8, repeat_penalty=1.15, stream=True)
                for chunk in stream:
                    raw += chunk["choices"][0]["delta"].get("content", "")
                    box.write(clean(raw) or "⏳ ...")
            answer = clean(raw) or "لم أتمكن من توليد جواب."
            box.write(answer)
            messages.append({"role": "assistant", "content": answer})
        except Exception as e:
            messages.pop()
            box.error(f"حدث خطأ: {type(e).__name__}. ابدأ محادثة جديدة وحاول مرة أخرى.")
