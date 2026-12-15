import os
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

import streamlit as st
from google import genai
from google.genai import types

# ---------------------------------------------------------------------------
# Configuration & Constants
# ---------------------------------------------------------------------------
SUPPORTED_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.5-flash-lite",
    "gemini-2.5-flash",
]

VIDEO_EXTENSIONS = ["mp4", "mov", "avi", "mkv", "webm", "mpeg", "mpg"]
AUDIO_EXTENSIONS = ["mp3", "wav", "m4a", "aac", "ogg", "flac"]
QA_EXTENSIONS = VIDEO_EXTENSIONS + AUDIO_EXTENSIONS + ["pdf", "txt", "md"]

DETAIL_LEVELS = {
    "Executive Brief": "concise (3-5 bullet points + 1 short overview paragraph)",
    "Detailed Breakdown": "structured and thorough with clear sections and bullet points",
    "Comprehensive Deep-Dive": "exhaustive, section-by-section analysis capturing nuances, examples, and edge cases",
}

LANGUAGES = [
    "Auto-detect (Match Media)",
    "English",
    "Pashto",
    "Urdu",
    "Arabic",
    "Spanish",
    "French",
]

CHUNK_SIZE_BYTES = 8 * 1024 * 1024  # 8 MB streaming chunks for large files


# ---------------------------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------------------------
def get_api_key(sidebar_key: str = "") -> Optional[str]:
    """Resolve Gemini API key: st.secrets -> environment variable -> sidebar input."""
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY")
        if secret_key and str(secret_key).strip():
            return str(secret_key).strip()
    except Exception:
        pass

    env_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if env_key:
        return env_key

    if sidebar_key and sidebar_key.strip():
        return sidebar_key.strip()

    return None


def get_client(api_key: str) -> genai.Client:
    """Create a Google GenAI SDK client."""
    return genai.Client(api_key=api_key)


def get_file_state_name(file_obj: Any) -> str:
    """Safely extract the state name from a Gemini File object."""
    state = getattr(file_obj, "state", None)
    if state is None:
        return "STATE_UNSPECIFIED"
    if hasattr(state, "name"):
        return str(state.name)
    return str(state)


def save_uploaded_temp_file(uploaded_file: Any) -> str:
    """Stream a Streamlit UploadedFile to a temporary file in 8 MB chunks."""
    suffix = Path(getattr(uploaded_file, "name", "media.bin")).suffix or ".bin"
    if hasattr(uploaded_file, "seek"):
        uploaded_file.seek(0)

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        while True:
            chunk = uploaded_file.read(CHUNK_SIZE_BYTES)
            if not chunk:
                break
            tmp.write(chunk)
        return tmp.name


def upload_and_wait_for_file(
    client: genai.Client,
    file_path: str,
    mime_type: Optional[str] = None,
    display_name: Optional[str] = None,
    poll_interval: float = 2.0,
    timeout_seconds: int = 600,
) -> Any:
    """Upload a large file via the Gemini Files API and poll until ACTIVE."""
    upload_config: dict[str, str] = {}
    if mime_type:
        upload_config["mime_type"] = mime_type
    if display_name:
        upload_config["display_name"] = display_name

    if upload_config:
        remote_file = client.files.upload(file=file_path, config=upload_config)
    else:
        remote_file = client.files.upload(file=file_path)

    deadline = time.monotonic() + timeout_seconds
    while get_file_state_name(remote_file) == "PROCESSING":
        if time.monotonic() >= deadline:
            raise TimeoutError(
                f"Timed out waiting for Gemini to process '{display_name or file_path}'."
            )
        time.sleep(poll_interval)
        remote_file = client.files.get(name=remote_file.name)

    state_name = get_file_state_name(remote_file)
    if state_name == "FAILED":
        error_info = getattr(remote_file, "error", None)
        raise RuntimeError(f"Gemini file processing failed: {error_info or 'Unknown error'}")

    return remote_file


def cleanup_remote_file(client: genai.Client, file_name: Optional[str]) -> None:
    """Best-effort deletion of a remote file from the Gemini Files API."""
    if not file_name:
        return
    try:
        client.files.delete(name=file_name)
    except Exception:
        pass


def cleanup_local_file(file_path: Optional[str]) -> None:
    """Best-effort deletion of a local temporary file."""
    if file_path and os.path.exists(file_path):
        try:
            os.remove(file_path)
        except OSError:
            pass


def build_video_prompt(
    detail_level: str,
    language: str,
    include_timestamps: bool,
    custom_focus: str = "",
) -> str:
    """Build the prompt for large video summarization."""
    detail_desc = DETAIL_LEVELS.get(detail_level, DETAIL_LEVELS["Detailed Breakdown"])
    lang_instruction = (
        "Write the summary in the same language as the video's primary spoken content."
        if language == "Auto-detect (Match Media)"
        else f"Write the entire summary in {language}."
    )
    timestamp_instruction = (
        "Include a **Timestamped Chapters** section using `[MM:SS]` or `[HH:MM:SS]` markers for every major topic shift or visual scene change."
        if include_timestamps
        else "Focus on thematic sections without timestamps."
    )
    focus_block = f"\nAdditional user focus: {custom_focus.strip()}" if custom_focus.strip() else ""

    return (
        f"You are an expert multimedia analyst. Analyze the provided video (both visual frames and audio track) "
        f"and produce a {detail_desc} summary.\n"
        f"{lang_instruction}\n"
        f"Structure the response in clean Markdown with:\n"
        f"1. **Overview** (2-4 sentences capturing the core purpose and conclusion)\n"
        f"2. **Key Takeaways** (bulleted insights)\n"
        f"3. {timestamp_instruction}\n"
        f"4. **Notable Visuals, Demos, or Quotes** (if applicable)"
        f"{focus_block}"
    )


def build_audio_prompt(
    detail_level: str,
    language: str,
    include_speakers: bool,
    include_action_items: bool,
    custom_focus: str = "",
) -> str:
    """Build the prompt for large audio summarization."""
    detail_desc = DETAIL_LEVELS.get(detail_level, DETAIL_LEVELS["Detailed Breakdown"])
    lang_instruction = (
        "Write the summary in the same language as the audio's primary spoken content."
        if language == "Auto-detect (Match Media)"
        else f"Write the entire summary in {language}."
    )
    speaker_instruction = (
        "Distinguish speakers where possible (e.g., Speaker 1, Speaker 2, or by name if introduced)."
        if include_speakers
        else "Summarize topics cohesively without needing speaker labels."
    )
    action_instruction = (
        "Include a dedicated **Action Items & Decisions** checklist at the end."
        if include_action_items
        else "Omit action-item checklists unless critical."
    )
    focus_block = f"\nAdditional user focus: {custom_focus.strip()}" if custom_focus.strip() else ""

    return (
        f"You are an expert audio analyst. Listen carefully to the entire audio recording and produce a {detail_desc} summary.\n"
        f"{lang_instruction}\n"
        f"{speaker_instruction}\n"
        f"Structure the response in clean Markdown with:\n"
        f"1. **Executive Summary**\n"
        f"2. **Main Topics & Discussion Points** (with `[MM:SS]` timestamps for key moments)\n"
        f"3. {action_instruction}"
        f"{focus_block}"
    )


def build_qa_studio_prompt(task_mode: str, language: str, question: str = "") -> str:
    """Build prompts for Feature 3: Media Q&A & Transcript Studio."""
    lang_instruction = (
        "Respond in the same language as the media (or the user's question)."
        if language == "Auto-detect (Match Media)"
        else f"Respond in {language}."
    )

    presets = {
        "Timestamped Transcript": (
            "Generate an accurate, clean transcript of the uploaded media with `[MM:SS]` timestamps "
            "at speaker turns or natural paragraph breaks. Remove meaningless filler sounds while preserving exact meaning."
        ),
        "Action Items & Decisions": (
            "Extract every concrete task, decision, deadline, and follow-up mentioned in the media. "
            "Format as a clear Markdown checklist grouped by owner or topic, citing `[MM:SS]` timestamps."
        ),
        "Study Notes & Quiz": (
            "Create structured study notes from this media: core concepts, definitions, key examples, "
            "and 5 self-test review questions with an answer key at the bottom."
        ),
        "Blog / Social Post": (
            "Turn the key insights from this media into a polished, engaging blog summary and 3 short social media takeaways."
        ),
    }

    if task_mode == "Custom Q&A":
        return (
            f"{lang_instruction}\n"
            f"Answer the user's question based strictly on the uploaded media. "
            f"Cite `[MM:SS]` timestamps wherever relevant.\n\n"
            f"Question: {question.strip()}"
        )

    base = presets.get(task_mode, presets["Timestamped Transcript"])
    return f"{lang_instruction}\n{base}"


def generate_summary_from_file(
    client: genai.Client,
    model_name: str,
    remote_file: Any,
    prompt: str,
) -> str:
    """Call Gemini generate_content with an uploaded Files API reference."""
    response = client.models.generate_content(
        model=model_name,
        contents=[remote_file, prompt],
    )
    return response.text or "No response text was returned by the model."


def generate_summary_from_youtube(
    client: genai.Client,
    model_name: str,
    youtube_url: str,
    prompt: str,
) -> str:
    """Call Gemini generate_content using a public YouTube URL."""
    response = client.models.generate_content(
        model=model_name,
        contents=types.Content(
            parts=[
                types.Part(file_data=types.FileData(file_uri=youtube_url)),
                types.Part(text=prompt),
            ]
        ),
    )
    return response.text or "No response text was returned by the model."


# ---------------------------------------------------------------------------
# Streamlit UI
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="MediaMind AI — Video, Audio & Q&A Studio",
        page_icon="🎬",
        layout="wide",
    )

    st.title("🎬 MediaMind AI")
    st.caption(
        "Summarize large videos & audio files, or chat with your media using Google AI Studio (Gemini Files API)."
    )

    # Sidebar configuration
    with st.sidebar:
        st.header("⚙️ Configuration")
        sidebar_api_key = st.text_input(
            "Google AI Studio API Key",
            type="password",
            help="Stored only in your current browser session unless configured in Streamlit Secrets or GEMINI_API_KEY env var.",
            placeholder="AIza...",
        )
        api_key = get_api_key(sidebar_api_key)
        if api_key:
            st.success("API Key ready", icon="✅")
        else:
            st.warning("Enter your Google AI Studio API key to begin.", icon="🔑")

        model_name = st.selectbox("Gemini Model", SUPPORTED_MODELS, index=0)
        detail_level = st.selectbox("Summary Detail", list(DETAIL_LEVELS.keys()), index=1)
        language = st.selectbox("Output Language", LANGUAGES, index=0)

        st.divider()
        st.markdown(
            "**How large files work:** Files are streamed to disk and uploaded via the "
            "**Gemini Files API** (supports up to 2 GB per file) and automatically cleaned up after processing."
        )

    tab_video, tab_audio, tab_studio = st.tabs(
        [
            "🎬 Large Video Summary",
            "🎧 Large Audio Summary",
            "💬 Media Q&A & Transcript Studio",
        ]
    )

    # -----------------------------------------------------------------------
    # Feature 1: Large Video Summary
    # -----------------------------------------------------------------------
    with tab_video:
        st.subheader("Summarize a Large Video or YouTube Video")
        source_type = st.radio(
            "Video Source",
            ["Upload Video File", "Public YouTube URL"],
            horizontal=True,
        )

        uploaded_video = None
        youtube_url = ""
        if source_type == "Upload Video File":
            uploaded_video = st.file_uploader(
                "Upload video",
                type=VIDEO_EXTENSIONS,
                key="video_uploader",
                help="Supports MP4, MOV, AVI, MKV, WebM, MPEG.",
            )
            if uploaded_video:
                size_mb = uploaded_video.size / (1024 * 1024)
                st.info(f"Selected: **{uploaded_video.name}** ({size_mb:.2f} MB)")
        else:
            youtube_url = st.text_input(
                "YouTube URL",
                placeholder="https://www.youtube.com/watch?v=...",
                key="youtube_url_input",
            )

        col1, col2 = st.columns([1, 2])
        with col1:
            include_timestamps = st.checkbox("Include Timestamped Chapters", value=True)
        with col2:
            video_focus = st.text_input(
                "Optional Focus Area",
                placeholder="e.g., Focus on architecture decisions and code demos",
                key="video_focus",
            )

        if st.button("✨ Generate Video Summary", type="primary", key="btn_video"):
            if not api_key:
                st.error("Please provide your Google AI Studio API Key in the sidebar.")
            elif source_type == "Upload Video File" and not uploaded_video:
                st.warning("Please upload a video file first.")
            elif source_type == "Public YouTube URL" and not youtube_url.strip():
                st.warning("Please enter a valid public YouTube URL.")
            else:
                client = get_client(api_key)
                prompt = build_video_prompt(detail_level, language, include_timestamps, video_focus)
                temp_path = None
                remote_file = None
                try:
                    with st.status("Analyzing video with Gemini...", expanded=True) as status:
                        if source_type == "Upload Video File" and uploaded_video is not None:
                            st.write("1/3 Streaming video to temporary storage...")
                            temp_path = save_uploaded_temp_file(uploaded_video)
                            st.write("2/3 Uploading to Gemini Files API & waiting for processing...")
                            remote_file = upload_and_wait_for_file(
                                client,
                                temp_path,
                                mime_type=uploaded_video.type or None,
                                display_name=uploaded_video.name,
                            )
                            st.write("3/3 Generating structured video summary...")
                            summary_text = generate_summary_from_file(
                                client, model_name, remote_file, prompt
                            )
                        else:
                            st.write("Analyzing YouTube video with Gemini...")
                            summary_text = generate_summary_from_youtube(
                                client, model_name, youtube_url.strip(), prompt
                            )
                        status.update(label="Video summary complete!", state="complete")

                    st.session_state["video_summary_result"] = summary_text
                except Exception as exc:
                    st.error(f"Video summarization failed: {exc}")
                finally:
                    if remote_file is not None:
                        cleanup_remote_file(client, getattr(remote_file, "name", None))
                    cleanup_local_file(temp_path)

        if "video_summary_result" in st.session_state:
            st.markdown("### 📝 Video Summary")
            st.markdown(st.session_state["video_summary_result"])
            st.download_button(
                "⬇️ Download Video Summary (.md)",
                data=st.session_state["video_summary_result"],
                file_name="video_summary.md",
                mime="text/markdown",
            )

    # -----------------------------------------------------------------------
    # Feature 2: Large Audio Summary
    # -----------------------------------------------------------------------
    with tab_audio:
        st.subheader("Summarize a Large Audio Recording")
        uploaded_audio = st.file_uploader(
            "Upload audio",
            type=AUDIO_EXTENSIONS,
            key="audio_uploader",
            help="Supports MP3, WAV, M4A, AAC, OGG, FLAC (lectures, podcasts, meetings).",
        )
        if uploaded_audio:
            size_mb = uploaded_audio.size / (1024 * 1024)
            st.info(f"Selected: **{uploaded_audio.name}** ({size_mb:.2f} MB)")

        col1, col2, col3 = st.columns([1, 1, 2])
        with col1:
            include_speakers = st.checkbox("Identify Speakers", value=True)
        with col2:
            include_action_items = st.checkbox("Extract Action Items", value=True)
        with col3:
            audio_focus = st.text_input(
                "Optional Focus Area",
                placeholder="e.g., Extract deadlines and pricing figures",
                key="audio_focus",
            )

        if st.button("✨ Generate Audio Summary", type="primary", key="btn_audio"):
            if not api_key:
                st.error("Please provide your Google AI Studio API Key in the sidebar.")
            elif not uploaded_audio:
                st.warning("Please upload an audio file first.")
            else:
                client = get_client(api_key)
                prompt = build_audio_prompt(
                    detail_level, language, include_speakers, include_action_items, audio_focus
                )
                temp_path = None
                remote_file = None
                try:
                    with st.status("Analyzing audio with Gemini...", expanded=True) as status:
                        st.write("1/3 Streaming audio to temporary storage...")
                        temp_path = save_uploaded_temp_file(uploaded_audio)
                        st.write("2/3 Uploading to Gemini Files API & waiting for processing...")
                        remote_file = upload_and_wait_for_file(
                            client,
                            temp_path,
                            mime_type=uploaded_audio.type or None,
                            display_name=uploaded_audio.name,
                        )
                        st.write("3/3 Generating structured audio summary...")
                        summary_text = generate_summary_from_file(
                            client, model_name, remote_file, prompt
                        )
                        status.update(label="Audio summary complete!", state="complete")

                    st.session_state["audio_summary_result"] = summary_text
                except Exception as exc:
                    st.error(f"Audio summarization failed: {exc}")
                finally:
                    if remote_file is not None:
                        cleanup_remote_file(client, getattr(remote_file, "name", None))
                    cleanup_local_file(temp_path)

        if "audio_summary_result" in st.session_state:
            st.markdown("### 📝 Audio Summary")
            st.markdown(st.session_state["audio_summary_result"])
            st.download_button(
    
