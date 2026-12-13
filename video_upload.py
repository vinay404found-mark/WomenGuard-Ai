from pathlib import Path
from datetime import datetime
from urllib.parse import urljoin

from supabase import create_client


def upload_incident_video(video_path, settings=None):
    """Upload an MP4 to a private Supabase bucket and return a 1-hour signed URL."""
    try:
        if settings is None:
            import streamlit as st
            settings = st.secrets

        video_path = Path(video_path)
        if not video_path.is_file():
            raise FileNotFoundError(f"Incident video not found: {video_path}")

        supabase_url = str(settings["SUPABASE_URL"]).strip().rstrip("/")
        supabase_key = settings["SUPABASE_KEY"]
        bucket = settings["SUPABASE_BUCKET"]

        supabase = create_client(supabase_url, supabase_key)
        remote_path = f"{datetime.now().strftime('%Y%m%d')}/{video_path.name}"

        with video_path.open("rb") as video_file:
            supabase.storage.from_(bucket).upload(
                path=remote_path,
                file=video_file,
                file_options={"content-type": "video/mp4", "upsert": "false"},
            )

        result = supabase.storage.from_(bucket).create_signed_url(remote_path, 3600)
        signed_path = result.get("signedURL") or result.get("signedUrl")
        if not signed_path:
            raise RuntimeError("Supabase did not return a signed URL")

        if signed_path.startswith("http://") or signed_path.startswith("https://"):
            video_url = signed_path
        else:
            video_url = urljoin(supabase_url + "/", signed_path.lstrip("/"))

        print(f"VIDEO UPLOADED: {video_path.name}", flush=True)
        return video_url

    except Exception as error:
        print(f"VIDEO UPLOAD ERROR: {error}", flush=True)
        return None
